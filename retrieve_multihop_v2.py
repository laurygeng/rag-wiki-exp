import os
import re
import math
import argparse
import json
import random
from collections import defaultdict, Counter
import numpy as np
import torch
import chromadb
from tqdm import tqdm
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

# ==========================================
# 混合检索策略参数（暂不上 Reranker）
# ==========================================
TOP_K_FINAL = 5
MAX_CHUNKS_PER_DOC = 2      # 同源文章限流：单篇文章最多保留几个 chunk
DENSE_TOP_K_MAIN = 8        # 稠密向量初筛数量
BM25_TOP_K_MAIN = 8         # 全库 BM25 关键词初筛数量
DENSE_TOP_K_SUPP = 5        # 补充库初筛数量
HOP1_MAX_CANDIDATES = 15    # 1-hop 图扩展上限
SOURCE_RECALL_TOP_N = 15    # 每个点名媒体定向初筛上限
SOURCE_BOOST = 0.08         # 命中题干点名媒体时的加分
SUPP_CORPUS_PATH = "data/mh_supplement.jsonl"
OUTPUT_PATH = "results/multihop_100_v2_retrieval.jsonl"

STOP_ENTITIES = {
    "The", "This", "That", "These", "Those", "In", "On", "At", "By", "For",
    "With", "From", "According", "Report", "Reports", "News", "Monday",
    "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
}

BM25_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "has", "have", "had", "not", "but", "what", "which", "who", "how", "does",
    "did", "its", "their", "about", "into", "over", "after", "more", "than",
    "also", "been", "being", "will", "would", "could", "should", "can", "may",
}


class SimpleBM25:
    """轻量纯 Python Okapi BM25，无需额外安装 rank_bm25"""
    def __init__(self, doc_id_to_text: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids = list(doc_id_to_text.keys())
        self.N = len(self.doc_ids)
        self.doc_freqs = {}
        self.doc_len = {}
        self.tf = {}
        self.inverted = defaultdict(list)

        total_len = 0
        for cid, text in doc_id_to_text.items():
            tokens = self.tokenize(text)
            self.doc_len[cid] = len(tokens)
            total_len += len(tokens)
            counts = Counter(tokens)
            self.tf[cid] = counts
            for tok in counts:
                self.inverted[tok].append(cid)

        self.avgdl = total_len / max(1, self.N)
        self.idf = {
            tok: math.log(1.0 + (self.N - len(cids) + 0.5) / (len(cids) + 0.5))
            for tok, cids in self.inverted.items()
        }

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return [
            w for w in re.findall(r"[a-z0-9]{2,}", text.lower())
            if w not in BM25_STOPWORDS
        ]

    def score_all(self, query: str) -> dict[str, float]:
        q_tokens = self.tokenize(query)
        scores = defaultdict(float)
        for tok in q_tokens:
            if tok not in self.inverted:
                continue
            idf = self.idf[tok]
            for cid in self.inverted[tok]:
                f = self.tf[cid][tok]
                dl = self.doc_len[cid]
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[cid] += idf * (f * (self.k1 + 1.0)) / denom
        return scores

    def top_k(self, query: str, k: int = 8) -> tuple[list[str], dict[str, float]]:
        scores = self.score_all(query)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [cid for cid, _ in ranked[:k]], scores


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


def extract_entities(text: str) -> set[str]:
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


def lexical_overlap_score(query: str, text: str) -> float:
    q_tokens = {w.lower() for w in re.findall(r"[a-zA-Z0-9]{3,}", query)}
    if not q_tokens:
        return 0.0
    t_tokens = {w.lower() for w in re.findall(r"[a-zA-Z0-9]{3,}", text[:1200])}
    return len(q_tokens & t_tokens) / len(q_tokens)


def get_source_aliases(source_name: str) -> list[str]:
    if not source_name:
        return []
    s = source_name.strip().lower()
    aliases = {s}
    for sep in ["|", "-"]:
        if sep in s:
            head = s.split(sep)[0].strip()
            if len(head) >= 4:
                aliases.add(head)
    return list(aliases)


def match_mentioned_sources(question: str, all_sources: list[str]) -> set[str]:
    q_low = question.lower()
    matched = set()
    for src in all_sources:
        for alias in get_source_aliases(src):
            if alias in q_low:
                matched.add(src)
                break
    return matched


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
    return selected


def build_main_graph_and_index():
    corpus_path = hf_hub_download(
        repo_id="yixuantt/MultiHopRAG",
        filename="corpus.json",
        repo_type="dataset",
    )
    with open(corpus_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    chunk_store = {}
    entity_to_chunks = defaultdict(set)
    doc_to_chunks = defaultdict(list)
    source_to_chunks = defaultdict(list)
    bm25_texts = {}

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
                "doc_idx": f"main_{doc_idx}",
                "chunk_idx": c_idx,
                "title": title,
                "source": source,
                "published_at": pub_date,
                "text": c_text,
                "entities": ents,
            }
            bm25_texts[cid] = f"{title} {source} {c_text}"
            doc_to_chunks[doc_idx].append(cid)
            if source:
                source_to_chunks[source].append(cid)
            for e in ents:
                entity_to_chunks[e].add(cid)

    max_entity_df = max(5, int(len(chunk_store) * 0.04))
    bridge_entities = {
        e: cids for e, cids in entity_to_chunks.items() if 2 <= len(cids) <= max_entity_df
    }

    adj = defaultdict(set)
    for _, cids in bridge_entities.items():
        cid_list = list(cids)
        for i in range(len(cid_list)):
            for j in range(i + 1, len(cid_list)):
                a, b = cid_list[i], cid_list[j]
                adj[a].add(b)
                adj[b].add(a)

    for doc_idx, cids in doc_to_chunks.items():
        for i in range(len(cids) - 1):
            a, b = cids[i], cids[i + 1]
            adj[a].add(b)
            adj[b].add(a)

    print(f"Building in-memory BM25 index over {len(bm25_texts)} chunks...")
    bm25_index = SimpleBM25(bm25_texts)
    return chunk_store, adj, source_to_chunks, bm25_index


def load_supp_chunk_map(supp_path=SUPP_CORPUS_PATH):
    supp_map = {}
    if not os.path.exists(supp_path):
        return supp_map
    with open(supp_path, "r", encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]
    for doc_idx, doc in enumerate(docs):
        chunks = chunk_text(doc.get("text", ""))
        for c_idx, c_text in enumerate(chunks):
            cid = f"{doc_idx}_{c_idx}"
            supp_map[cid] = {
                "chunk_id": cid,
                "doc_idx": f"supp_{doc_idx}",
                "title": doc.get("title", ""),
                "source": doc.get("source", "Wikipedia"),
                "text": c_text,
            }
    return supp_map


def fetch_embeddings_map(collection, chunk_ids):
    if not chunk_ids:
        return {}
    unique_ids = list(dict.fromkeys(chunk_ids))
    res = collection.get(ids=unique_ids, include=["embeddings"])
    ids = res.get("ids") or []
    embs = res.get("embeddings")
    if embs is None or len(embs) == 0:
        return {}
    return {cid: np.array(emb, dtype=np.float32) for cid, emb in zip(ids, embs)}


def select_with_doc_cap(candidates, top_k=TOP_K_FINAL, max_per_doc=MAX_CHUNKS_PER_DOC):
    sorted_cands = sorted(candidates, key=lambda x: x["score"], reverse=True)
    doc_counts = defaultdict(int)
    selected = []
    overflow = []

    for c in sorted_cands:
        d_key = c["doc_idx"]
        if doc_counts[d_key] < max_per_doc:
            selected.append(c)
            doc_counts[d_key] += 1
        else:
            overflow.append(c)
        if len(selected) == top_k:
            return selected

    for c in overflow:
        selected.append(c)
        if len(selected) == top_k:
            break
    return selected


def parse_title_from_header(text: str) -> str:
    m = re.search(r"Title: (.*?) \| Source:", text.split("\n", 1)[0])
    return m.group(1) if m else ""


def build_candidate_pool(
    pool, final_chunks, q_vec, main_col, main_store, bm25_scores, max_bm25,
    mentioned_sources, dense_k, bm25_k, pool_size,
):
    """可选导出：给下游 reranker 用的候选池（不参与、也不改变上面的 v2 Top-5 选择）。

    候选 = v2 自己的候选池 + 更宽的稠密 Top-dense_k + 更宽的 BM25 Top-bm25_k，
    全部用与 v2 相同的混合打分公式，按分数截断到 pool_size（v2 Top-5 一定保留）。
    """
    ext = {}
    for key, c in pool.items():
        d = dict(c)
        d["key"] = key
        ext[key] = d

    res = main_col.query(
        query_embeddings=[q_vec.tolist()],
        n_results=dense_k,
        include=["distances"],
    )
    wide_ids = res["ids"][0] if res and res.get("ids") else []
    wide_dists = res["distances"][0] if res and res.get("distances") else []
    sims = {cid: 1.0 - float(d) for cid, d in zip(wide_ids, wide_dists)}
    stage_of = {cid: "pool_dense" for cid in sims}

    bm25_ranked = [cid for cid, _ in sorted(bm25_scores.items(), key=lambda x: x[1], reverse=True)[:bm25_k]]
    need_emb = [cid for cid in bm25_ranked if cid in main_store and cid not in sims and f"main:{cid}" not in ext]
    emb_map = fetch_embeddings_map(main_col, need_emb)
    for cid in need_emb:
        if cid in emb_map:
            sims[cid] = float(np.dot(q_vec, emb_map[cid]))
            stage_of[cid] = "pool_bm25"

    for cid, sim in sims.items():
        key = f"main:{cid}"
        if key in ext or cid not in main_store:
            continue
        meta = main_store[cid]
        bm25_norm = bm25_scores.get(cid, 0.0) / max_bm25
        boost = SOURCE_BOOST if meta["source"] in mentioned_sources else 0.0
        header = f"[DB: multihop_db | Title: {meta['title']} | Source: {meta['source']} | Date: {meta['published_at']}]\n"
        ext[key] = {
            "key": key,
            "chunk_id": cid,
            "doc_idx": meta["doc_idx"],
            "db_source": "multihop_db",
            "retrieval_stage": stage_of[cid],
            "score": float(0.70 * sim + 0.30 * bm25_norm + boost),
            "text": header + meta["text"],
        }

    final_keys = [
        ("main:" if c["db_source"] == "multihop_db" else "supp:") + c["chunk_id"] for c in final_chunks
    ]
    ranked = sorted(ext.values(), key=lambda x: x["score"], reverse=True)
    kept = ranked[:pool_size]
    kept_keys = {c["key"] for c in kept}
    kept.extend(ext[k] for k in final_keys if k not in kept_keys)
    for c in kept:
        c["title"] = parse_title_from_header(c["text"])
        c["in_v2_top5"] = c["key"] in final_keys
    return kept, final_keys


def main():
    parser = argparse.ArgumentParser(description="MultiHop-RAG v2 hybrid retrieval")
    parser.add_argument(
        "--save-pool", default=None, metavar="PATH",
        help="可选：额外把每题的候选池写到该 jsonl（供 rerank_multihop.py 使用）。不加此参数时行为与输出完全不变。",
    )
    parser.add_argument("--pool-dense-k", type=int, default=50, help="候选池里稠密检索的宽度")
    parser.add_argument("--pool-bm25-k", type=int, default=50, help="候选池里 BM25 的宽度")
    parser.add_argument("--pool-size", type=int, default=50, help="每题候选池保留的候选数")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    models_dir = os.environ.get("EXISTING_MODELS_DIR", os.path.expanduser("~/.cache/huggingface"))
    device = get_device()

    samples = load_100_multihop_samples()
    main_store, adj, source_to_chunks, bm25_index = build_main_graph_and_index()
    all_sources = list(source_to_chunks.keys())
    supp_store = load_supp_chunk_map()

    print(f"Loading embedding model (BAAI/bge-large-en-v1.5) on {device}...")
    embed_model = SentenceTransformer(
        "BAAI/bge-large-en-v1.5",
        device=device,
        cache_folder=models_dir,
        local_files_only=True,
    )

    main_col = chromadb.PersistentClient(path="chroma_db/multihop_db").get_collection("multihop")

    supp_col = None
    if os.path.exists("chroma_db/multihop_supp_db"):
        try:
            supp_col = chromadb.PersistentClient(path="chroma_db/multihop_supp_db").get_collection("multihop_supp")
        except Exception as e:
            print(f"Warning: could not open multihop_supp_db ({e}), using multihop_db only.")

    db_usage_stats = defaultdict(int)
    stage_stats = defaultdict(int)

    pool_f = open(args.save_pool, "w", encoding="utf-8") if args.save_pool else None

    with open(OUTPUT_PATH, "w", encoding="utf-8") as out_f:
        for item in tqdm(samples, desc="Hybrid (Dense + BM25 + 1-Hop + Source) Retrieval"):
            q = item["question"]
            q_ents = extract_entities(q)
            mentioned_sources = match_mentioned_sources(q, all_sources)

            q_vec = embed_model.encode(q, normalize_embeddings=True)
            q_emb = [q_vec.tolist()]

            # 全库 BM25 打分（并归一化到 [0, 1] 方便与余弦相似度融合）
            bm25_top_ids, bm25_scores = bm25_index.top_k(q, k=BM25_TOP_K_MAIN)
            max_bm25 = max(bm25_scores.values()) if bm25_scores else 1.0
            if max_bm25 <= 0:
                max_bm25 = 1.0

            pool = {}

            # 1. 原库稠密检索 (Dense Top-8)
            res_main = main_col.query(
                query_embeddings=q_emb,
                n_results=DENSE_TOP_K_MAIN,
                include=["documents", "metadatas", "distances"],
            )
            seed_ids = res_main["ids"][0] if res_main and res_main.get("ids") else []
            seed_dists = res_main["distances"][0] if res_main and res_main.get("distances") else []

            for idx, cid in enumerate(seed_ids):
                if cid not in main_store:
                    continue
                meta = main_store[cid]
                sim = 1.0 - float(seed_dists[idx]) if idx < len(seed_dists) else 0.5
                bm25_norm = bm25_scores.get(cid, 0.0) / max_bm25
                boost = SOURCE_BOOST if meta["source"] in mentioned_sources else 0.0
                score = 0.70 * sim + 0.30 * bm25_norm + boost
                header = f"[DB: multihop_db | Title: {meta['title']} | Source: {meta['source']} | Date: {meta['published_at']}]\n"
                pool[f"main:{cid}"] = {
                    "chunk_id": cid,
                    "doc_idx": meta["doc_idx"],
                    "db_source": "multihop_db",
                    "retrieval_stage": "dense_main",
                    "score": float(score),
                    "text": header + meta["text"],
                }

            # 2. 收集三路补充候选：全库 BM25 Top-8 + 1-hop 图扩展 + 点名媒体定向召回
            bm25_extra_ids = [cid for cid in bm25_top_ids if cid in main_store and f"main:{cid}" not in pool]

            hop1_ids = []
            for cid in seed_ids[:5]:
                for nb_id in adj.get(cid, []):
                    if nb_id in main_store and f"main:{nb_id}" not in pool:
                        hop1_ids.append(nb_id)
            hop1_ids = list(dict.fromkeys(hop1_ids))
            hop1_ids.sort(key=lambda x: len(q_ents & main_store[x]["entities"]), reverse=True)
            hop1_ids = hop1_ids[:HOP1_MAX_CANDIDATES]

            source_recall_ids = []
            if mentioned_sources:
                for src in mentioned_sources:
                    cids_of_src = [c for c in source_to_chunks[src] if f"main:{c}" not in pool]
                    cids_of_src.sort(
                        key=lambda x: (bm25_scores.get(x, 0.0), len(q_ents & main_store[x]["entities"])),
                        reverse=True,
                    )
                    source_recall_ids.extend(cids_of_src[:SOURCE_RECALL_TOP_N])
                source_recall_ids = list(dict.fromkeys(source_recall_ids))

            # 一次性从 ChromaDB 取出真实向量，所有主库候选按同一公式公平竞争
            extra_ids = list(dict.fromkeys(bm25_extra_ids + hop1_ids + source_recall_ids))
            emb_map = fetch_embeddings_map(main_col, extra_ids)

            def add_main_candidate(cid, stage, tag):
                if cid not in emb_map or f"main:{cid}" in pool:
                    return
                meta = main_store[cid]
                sim = float(np.dot(q_vec, emb_map[cid]))
                bm25_norm = bm25_scores.get(cid, 0.0) / max_bm25
                boost = SOURCE_BOOST if meta["source"] in mentioned_sources else 0.0
                score = 0.70 * sim + 0.30 * bm25_norm + boost
                header = f"[DB: multihop_db ({tag}) | Title: {meta['title']} | Source: {meta['source']} | Date: {meta['published_at']}]\n"
                pool[f"main:{cid}"] = {
                    "chunk_id": cid,
                    "doc_idx": meta["doc_idx"],
                    "db_source": "multihop_db",
                    "retrieval_stage": stage,
                    "score": float(score),
                    "text": header + meta["text"],
                }

            for cid in bm25_extra_ids:
                add_main_candidate(cid, "bm25_main", "bm25")
            for cid in hop1_ids:
                add_main_candidate(cid, "graph_1hop_main", "1-hop")
            for cid in source_recall_ids:
                add_main_candidate(cid, "source_recall_main", "source-match")

            # 3. 补充库 multihop_supp_db 检索（仅对非 null_query 启用）
            if supp_col is not None and item.get("sub_type") != "null_query":
                res_supp = supp_col.query(
                    query_embeddings=q_emb,
                    n_results=DENSE_TOP_K_SUPP,
                    include=["documents", "metadatas", "distances"],
                )
                s_ids = res_supp["ids"][0] if res_supp and res_supp.get("ids") else []
                s_dists = res_supp["distances"][0] if res_supp and res_supp.get("distances") else []
                s_docs = res_supp["documents"][0] if res_supp and res_supp.get("documents") else []
                s_metas = res_supp["metadatas"][0] if res_supp and res_supp.get("metadatas") else []

                for idx, cid in enumerate(s_ids):
                    sim = 1.0 - float(s_dists[idx]) if idx < len(s_dists) else 0.4
                    info = supp_store.get(cid, {})
                    title = info.get("title") or (s_metas[idx].get("title", "") if idx < len(s_metas) else "")
                    source = info.get("source") or (s_metas[idx].get("source", "Wikipedia") if idx < len(s_metas) else "Wikipedia")
                    body_txt = info.get("text") or (s_docs[idx] if idx < len(s_docs) else "")
                    lex = lexical_overlap_score(q, f"{title} {body_txt}")
                    score = 0.72 * sim + 0.18 * lex
                    header = f"[DB: multihop_supp_db | Title: {title} | Source: {source}]\n"
                    pool[f"supp:{cid}"] = {
                        "chunk_id": cid,
                        "doc_idx": info.get("doc_idx", f"supp_doc_{cid}"),
                        "db_source": "multihop_supp_db",
                        "retrieval_stage": "dense_supp",
                        "score": float(score),
                        "text": header + body_txt,
                    }

            # 4. 同源限流 + 截断到 Top-5
            final_chunks = select_with_doc_cap(
                list(pool.values()),
                top_k=TOP_K_FINAL,
                max_per_doc=MAX_CHUNKS_PER_DOC,
            )

            used_dbs = sorted({c["db_source"] for c in final_chunks})
            db_usage_stats["+".join(used_dbs) if used_dbs else "none"] += 1
            for c in final_chunks:
                stage_stats[c["retrieval_stage"]] += 1

            record = {
                "id": item["id"],
                "dataset": item.get("dataset", "MultiHop-RAG"),
                "type": item.get("type", "multihop"),
                "sub_type": item.get("sub_type", ""),
                "question": q,
                "answer": item["answer"],
                "used_dbs": used_dbs,
                "mentioned_sources": sorted(mentioned_sources),
                "seed_ids": seed_ids,
                "retrieved": final_chunks,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

            if pool_f is not None:
                candidates, final_keys = build_candidate_pool(
                    pool, final_chunks, q_vec, main_col, main_store, bm25_scores, max_bm25,
                    mentioned_sources, args.pool_dense_k, args.pool_bm25_k, args.pool_size,
                )
                pool_record = {
                    "id": item["id"],
                    "dataset": item.get("dataset", "MultiHop-RAG"),
                    "type": item.get("type", "multihop"),
                    "sub_type": item.get("sub_type", ""),
                    "question": q,
                    "answer": item["answer"],
                    "mentioned_sources": sorted(mentioned_sources),
                    "v2_top5_keys": final_keys,
                    "candidates": candidates,
                }
                pool_f.write(json.dumps(pool_record, ensure_ascii=False) + "\n")

    if pool_f is not None:
        pool_f.close()
        print(f"Saved candidate pool to {args.save_pool}")

    print(f"\nDone! Saved to {OUTPUT_PATH}")
    print("Database usage breakdown across 100 samples:")
    for k, v in db_usage_stats.items():
        print(f"  - {k}: {v}")
    print("Top-5 chunks by retrieval_stage (total 500 chunks):")
    for k, v in stage_stats.items():
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()