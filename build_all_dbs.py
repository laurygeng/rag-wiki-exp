import os
import re
import json
import torch
import chromadb
import wikipedia
from tqdm import tqdm
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

# ==========================================
# 配置开关（按需开启/关闭，避免重复耗时）
# ==========================================
RUN_DB1_MULTIHOP = False      # 1. 原 MultiHop-RAG (609篇) 向量库（已有则保持 False）
RUN_FETCH_MH_SUPP = True      # 2. 抓取 MultiHop 补充 Wikipedia 条目并存盘
RUN_DB2_MH_SUPP = True        # 3. 用刚存好的补充语料构建独立向量库 multihop_supp_db
RUN_DB3_WIKI_SATA = False     # 4. 原 wiki_corpus + sata_corpus -> wiki_db（需要时改 True）

MH_SUPP_PATH = "data/mh_supplement.jsonl"
MH_RETRIEVAL_REF = "results/multihop_100_graph_retrieval.jsonl"

MEDIA_AND_STOP = {
    "The", "This", "That", "These", "Those", "In", "On", "At", "By", "For",
    "With", "From", "Who", "Which", "What", "Where", "When", "Does", "Did",
    "According", "Considering", "Report", "Reports", "News", "Article",
    "The Verge", "TechCrunch", "Fortune", "Sporting News", "Engadget",
    "The Guardian", "Polygon", "Mashable", "Wired", "The Age", "Yardbarker",
    "TalkSport", "Sky Sports", "The New York Times", "The Independent",
    "FOX News", "Cnbc", "World Business News Leader", "CBSSports", "The Roar",
    "Business Today", "Sports Writers Blog",
}

os.makedirs("chroma_db", exist_ok=True)
os.makedirs("data", exist_ok=True)

MODELS_DIR = os.environ.get("EXISTING_MODELS_DIR", os.path.expanduser("~/.cache/huggingface"))
device = "mps" if torch.backends.mps.is_available() else "cpu"
batch_size = 64 if device == "mps" else 256

print(f"Loading local embedding model (BAAI/bge-large-en-v1.5) on {device}...")
embed_model = SentenceTransformer(
    "BAAI/bge-large-en-v1.5",
    device=device,
    cache_folder=MODELS_DIR,
    local_files_only=True,
)


def chunk_text(text, chunk_words=350, overlap_words=50):
    words = text.split()
    chunks = []
    step = max(1, chunk_words - overlap_words)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + chunk_words])
        if len(chunk.strip()) > 30:
            chunks.append(chunk)
    return chunks


def extract_query_entities(text: str) -> list[str]:
    cands = re.findall(r"\b[A-Z][a-zA-Z0-9\-]*(?:\s+[A-Z][a-zA-Z0-9\-]*){0,3}\b", text)
    seen, ents = set(), []
    for c in cands:
        c = c.strip()
        if len(c) < 2 or c in MEDIA_AND_STOP or c.split()[0] in MEDIA_AND_STOP:
            continue
        if c not in seen:
            seen.add(c)
            ents.append(c)
    return ents


def ingest_to_chroma(db_path, collection_name, docs):
    client = chromadb.PersistentClient(path=db_path)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    col = client.create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})

    all_chunks, all_ids, all_metas = [], [], []
    for doc_idx, doc in enumerate(docs):
        chunks = chunk_text(doc["text"])
        for c_idx, c in enumerate(chunks):
            all_chunks.append(c)
            all_ids.append(f"{doc_idx}_{c_idx}")
            all_metas.append({
                "title": doc.get("title", ""),
                "source": doc.get("source", ""),
            })

    print(f"[{collection_name}] Encoding and ingesting {len(all_chunks)} chunks...")
    for i in tqdm(range(0, len(all_chunks), batch_size)):
        batch_texts = all_chunks[i : i + batch_size]
        embs = embed_model.encode(batch_texts, normalize_embeddings=True).tolist()
        col.add(
            ids=all_ids[i : i + batch_size],
            embeddings=embs,
            documents=batch_texts,
            metadatas=all_metas[i : i + batch_size],
        )
    print(f"[{collection_name}] Ingestion complete.")


def fetch_multihop_supplement(out_path, ref_path):
    """先拉取并保存 MultiHop 补充 Wikipedia 语料（按实体搜索，跳过 null_query）"""
    if os.path.exists(out_path):
        print(f"Loading existing supplement corpus from {out_path}...")
        with open(out_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    queries = []
    if os.path.exists(ref_path):
        with open(ref_path, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("sub_type") != "null_query" and row.get("question"):
                    queries.append(row["question"])
    elif os.path.exists("data/benchmark_400.jsonl"):
        with open("data/benchmark_400.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("dataset") == "MultiHop-RAG" and row.get("sub_type") != "null_query":
                    queries.append(row["question"])

    wikipedia.set_lang("en")
    seen_titles = set()
    supp_docs = []

    print(f"Fetching Wikipedia supplement entries (by entity) for {len(queries)} non-null questions...")
    for q in tqdm(queries):
        ents = extract_query_entities(q)[:3]  # 每题取前 3 个核心实体
        for ent in ents:
            try:
                titles = wikipedia.search(ent, results=1)
                for t in titles:
                    if t in seen_titles:
                        continue
                    try:
                        page = wikipedia.page(t, auto_suggest=False)
                        seen_titles.add(t)
                        supp_docs.append({
                            "title": page.title,
                            "source": "Wikipedia",
                            "text": page.summary,
                        })
                    except Exception:
                        continue
            except Exception:
                continue

    with open(out_path, "w", encoding="utf-8") as f:
        for d in supp_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"Saved {len(supp_docs)} supplement docs to {out_path}.")
    return supp_docs


# --- Step 1: 原 MultiHop-RAG 609 篇建库 ---
if RUN_DB1_MULTIHOP:
    print("Fetching MultiHop-RAG corpus...")
    mh_corpus = load_dataset("yixuantt/MultiHopRAG", "corpus", split="train")
    mh_docs = [
        {"title": r.get("title", ""), "source": r.get("source", ""), "text": r["body"]}
        for r in mh_corpus
    ]
    ingest_to_chroma("chroma_db/multihop_db", "multihop", mh_docs)

# --- Step 2 & 3: 先存好补充语料，再建独立补充库 ---
supp_docs = []
if RUN_FETCH_MH_SUPP or RUN_DB2_MH_SUPP:
    supp_docs = fetch_multihop_supplement(MH_SUPP_PATH, MH_RETRIEVAL_REF)

if RUN_DB2_MH_SUPP and supp_docs:
    ingest_to_chroma("chroma_db/multihop_supp_db", "multihop_supp", supp_docs)

# --- Step 4: 可选的 wiki_db ---
if RUN_DB3_WIKI_SATA:
    wiki_corpus_path = "data/wiki_corpus.jsonl"
    if not os.path.exists(wiki_corpus_path):
        with open("data/benchmark_400.jsonl", "r", encoding="utf-8") as f:
            samples = [
                json.loads(line) for line in f
                if json.loads(line)["dataset"] in ["SimpleQA", "MMLU-Pro"]
            ]
        seen_titles = set()
        wiki_docs = []
        for item in tqdm(samples):
            try:
                titles = wikipedia.search(item["question"][:150], results=5)
                for t in titles:
                    if t in seen_titles:
                        continue
                    try:
                        page = wikipedia.page(t, auto_suggest=False)
                        seen_titles.add(t)
                        wiki_docs.append({"title": page.title, "source": "Wikipedia", "text": page.content})
                    except Exception:
                        continue
            except Exception:
                continue
        with open(wiki_corpus_path, "w", encoding="utf-8") as f:
            for d in wiki_docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    else:
        with open(wiki_corpus_path, "r", encoding="utf-8") as f:
            wiki_docs = [json.loads(line) for line in f]

    sata_docs = []
    if os.path.exists("data/sata_corpus.jsonl"):
        with open("data/sata_corpus.jsonl", "r", encoding="utf-8") as f:
            sata_docs = [json.loads(line) for line in f]

    ingest_to_chroma("chroma_db/wiki_db", "wiki", wiki_docs + sata_docs)

print("All requested database tasks finished!")