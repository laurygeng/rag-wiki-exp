import os
import re
import json
import random
from collections import defaultdict
import torch
import chromadb
from tqdm import tqdm
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

# 可选：如果不想加载 Reranker，可设为 None
RERANKER_NAME = "BAAI/bge-reranker-large"
USE_RERANKER = True


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def chunk_text(text, chunk_words=350, overlap_words=50):
    words = text.split()
    chunks = []
    step = max(1, chunk_words - overlap_words)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_words])
        if len(chunk.strip()) > 30:
            chunks.append(chunk)
    return chunks


STOP_ENTITIES = {
    "The", "This", "That", "These", "Those", "In", "On", "At", "By", "For",
    "With", "From", "According", "Report", "Reports", "News", "Monday",
    "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
}


def extract_entities(text: str) -> set[str]:
    """轻量规则抽取专有名词/实体短语（无需额外大模型 API）"""
    candidates = re.findall(r"\b[A-Z][a-zA-Z0-9\-]*(?:\s+[A-Z][a-zA-Z0-9\-]*){0,3}\b", text)
    entities = set()
    for ent in candidates:
        ent = ent.strip()
        if len(ent) < 2:
            continue
        first_word = ent.split()[0]
        if ent in STOP_ENTITIES or first_word in STOP_ENTITIES:
            continue
        entities.add(ent)
    return entities


def load_100_multihop_samples(benchmark_path="data/benchmark_400.jsonl", seed=42):
    sub_types = ["inference_query", "comparison_query", "temporal_query", "null_query"]
    grouped = defaultdict(list)

    if os.path.exists(benchmark_path):
        with open(benchmark_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("dataset") == "MultiHop-RAG" and row.get("sub_type") in sub_types:
                    grouped[row["sub_type"]].append(row)
    else:
        mh_path = hf_hub_download(
            repo_id="yixuantt/MultiHopRAG",
            filename="MultiHopRAG.json",
            repo_type="dataset",
        )
        with open(mh_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for idx, item in enumerate(raw):
            st = item.get("query_type") or item.get("sub_type")
            if st in sub_types:
                ans = item.get("answer", "")
                if isinstance(ans, str):
                    ans = [ans]
                grouped[st].append({
                    "id": item.get("id", f"multihop_{idx}"),
                    "dataset": "MultiHop-RAG",
                    "type": "multihop",
                    "sub_type": st,
                    "question": item.get("query") or item.get("question", ""),
                    "options": [],
                    "answer": ans,
                    "db_name": "multihop_db",
                })

    rng = random.Random(seed)
    selected = []
    for st in sub_types:
        items = grouped[st]
        if len(items) > 25:
            items = rng.sample(items, 25)
        selected.extend(items[:25])

    print(f"Loaded {len(selected)} MultiHop-RAG samples (target: 25 per sub_type).")
    for st in sub_types:
        cnt = sum(1 for x in selected if x["sub_type"] == st)
        print(f"  - {st}: {cnt}")
    return selected


def build_lightweight_graph():
    """基于 MultiHop-RAG 609 篇语料构建轻量实体-切片图"""
    corpus_path = hf_hub_download(
        repo_id="yixuantt/MultiHopRAG",
        filename="corpus.json",
        repo_type="dataset",
    )
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    chunk_store = {}          # chunk_id -> dict(text, title, source, published_at, doc_idx, chunk_idx, entities)
    entity_to_chunks = defaultdict(set)
    doc_to_chunks = defaultdict(list)

    for doc_idx, doc in enumerate(corpus):
        title = doc.get("title", "")
        body = doc.get("body", "")
        source = doc.get("source", "")
        pub_date = str(doc.get("published_at", ""))[:10]
        chunks = chunk_text(body)

        for c_idx, c_text in enumerate(chunks):
            cid = f"{doc_idx}_{c_idx}"
            ents = extract_entities(f"{title} {c_text[:400]}")
            chunk_store[cid] = {
                "chunk_id": cid,
                "doc_idx": doc_idx,
                "chunk_idx": c_idx,
                "title": title,
                "source": source,
                "published_at": pub_date,
                "text": c_text,
                "entities": ents,
            }
            doc_to_chunks[doc_idx].append(cid)
            for e in ents:
                entity_to_chunks[e].add(cid)

    # 过滤掉出现在过多切片里的泛化词（如常见媒体名/高频词），保留更有区分度的桥梁实体
    max_entity_df = max(5, int(len(chunk_store) * 0.04))
    bridge_entities = {
        e: cids for e, cids in entity_to_chunks.items() if 2 <= len(cids) <= max_entity_df
    }

    # 构建 1-hop 邻接表
    adj = defaultdict(set)
    for e, cids in bridge_entities.items():
        cid_list = list(cids)
        for i in range(len(cid_list)):
            for j in range(i + 1, len(cid_list)):
                a, b = cid_list[i], cid_list[j]
                adj[a].add(b)
                adj[b].add(a)

    # 补充同篇文章相邻切片的连接
    for doc_idx, cids in doc_to_chunks.items():
        for i in range(len(cids) - 1):
            a, b = cids[i], cids[i + 1]
            adj[a].add(b)
            adj[b].add(a)

    print(
        f"Graph built: {len(chunk_store)} chunks, "
        f"{len(bridge_entities)} bridge entities, "
        f"{sum(len(v) for v in adj.values()) // 2} undirected 1-hop edges."
    )
    return chunk_store, adj


def main():
    os.makedirs("results", exist_ok=True)
    models_dir = os.environ.get("EXISTING_MODELS_DIR", os.path.expanduser("~/.cache/huggingface"))
    device = get_device()

    samples = load_100_multihop_samples()
    chunk_store, adj = build_lightweight_graph()

    print(f"Loading embedding model (BAAI/bge-large-en-v1.5) on {device}...")
    embed_model = SentenceTransformer(
        "BAAI/bge-large-en-v1.5",
        device=device,
        cache_folder=models_dir,
        local_files_only=False,
    )

    reranker = None
    if USE_RERANKER and RERANKER_NAME:
        try:
            from sentence_transformers import CrossEncoder
            print(f"Loading reranker ({RERANKER_NAME}) on {device}...")
            reranker = CrossEncoder(RERANKER_NAME, device=device)
        except Exception as e:
            print(f"Reranker skipped ({e}), falling back to hybrid score ranking.")

    client = chromadb.PersistentClient(path="chroma_db/multihop_db")
    col = client.get_collection(name="multihop")

    output_path = "results/multihop_100_graph_retrieval.jsonl"
    with open(output_path, "w", encoding="utf-8") as out_f:
        for item in tqdm(samples, desc="Graph RAG Retrieval"):
            q = item["question"]
            q_ents = extract_entities(q)

            # Step 1: 稠密向量初筛（Seed Top-5）
            q_emb = embed_model.encode([q], normalize_embeddings=True).tolist()
            res = col.query(
                query_embeddings=q_emb,
                n_results=5,
                include=["documents", "metadatas", "distances"],
            )

            seed_ids = res["ids"][0] if res and res.get("ids") else []
            seed_dists = res["distances"][0] if res and res.get("distances") else []

            candidate_scores = {}
            for idx, cid in enumerate(seed_ids):
                # cosine distance -> similarity approx (1 - dist)
                sim = 1.0 - float(seed_dists[idx]) if idx < len(seed_dists) else 0.5
                candidate_scores[cid] = sim

            # Step 2: 1-hop 图扩展（从 Seed 顺着图邻居往外扩 1 跳，最多扩出 15 个额外候选）
            hop1_candidates = []
            for cid in seed_ids:
                for nb_id in adj.get(cid, []):
                    if nb_id not in candidate_scores and nb_id in chunk_store:
                        hop1_candidates.append(nb_id)

            # 优先保留与问题实体有重叠的 1-hop 邻居
            hop1_candidates.sort(
                key=lambda x: len(q_ents & chunk_store[x]["entities"]),
                reverse=True,
            )
            for nb_id in hop1_candidates[:15]:
                overlap = len(q_ents & chunk_store[nb_id]["entities"])
                candidate_scores[nb_id] = 0.35 + 0.08 * overlap

            # Step 3: 收集候选文本并重排/截断到 Top-5
            cand_ids = list(candidate_scores.keys())
            cand_texts = []
            for cid in cand_ids:
                if cid in chunk_store:
                    meta = chunk_store[cid]
                    header = f"[Title: {meta['title']} | Source: {meta['source']} | Date: {meta['published_at']}]\n"
                    cand_texts.append((cid, header + meta["text"]))

            if reranker is not None and len(cand_texts) > 0:
                pairs = [[q, t] for _, t in cand_texts]
                rr_scores = reranker.predict(pairs)
                ranked = sorted(
                    zip([cid for cid, _ in cand_texts], [t for _, t in cand_texts], rr_scores),
                    key=lambda x: float(x[2]),
                    reverse=True,
                )[:5]
                retrieved_chunks = [
                    {"chunk_id": cid, "score": float(sc), "text": txt}
                    for cid, txt, sc in ranked
                ]
            else:
                ranked = sorted(
                    cand_texts,
                    key=lambda x: candidate_scores.get(x[0], 0.0),
                    reverse=True,
                )[:5]
                retrieved_chunks = [
                    {"chunk_id": cid, "score": float(candidate_scores.get(cid, 0.0)), "text": txt}
                    for cid, txt in ranked
                ]

            record = {
                "id": item["id"],
                "sub_type": item["sub_type"],
                "question": q,
                "answer": item["answer"],
                "seed_ids": seed_ids,
                "retrieved": retrieved_chunks,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Done! Saved 100 retrieval results to {output_path}")


if __name__ == "__main__":
    main()