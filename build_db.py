import os
import json
import wikipedia
import chromadb
from tqdm import tqdm
from datasets import load_dataset
from sentence_transformers import SentenceTransformer


import torch

MODELS_DIR = os.environ.get("EXISTING_MODELS_DIR", os.path.expanduser("~/.cache/huggingface"))
device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"Loading local embedding model (BAAI/bge-large-en-v1.5) on {device}...")
embed_model = SentenceTransformer(
    "BAAI/bge-large-en-v1.5",
    device=device,
    cache_folder=MODELS_DIR,
    local_files_only=True,  # 刚才已经下载好了，现在可以直接设 True 离线读取
)

def chunk_text(text, chunk_words=350, overlap_words=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_words - overlap_words):
        chunk = " ".join(words[i:i + chunk_words])
        if len(chunk.strip()) > 30:
            chunks.append(chunk)
    return chunks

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
            all_metas.append({"title": doc.get("title", "")})

    print(f"[{collection_name}] Encoding and ingesting {len(all_chunks)} chunks...")
    batch_size = 256
    for i in tqdm(range(0, len(all_chunks), batch_size)):
        batch_texts = all_chunks[i:i + batch_size]
        embs = embed_model.encode(batch_texts, normalize_embeddings=True).tolist()
        col.add(
            ids=all_ids[i:i + batch_size],
            embeddings=embs,
            documents=batch_texts,
            metadatas=all_metas[i:i + batch_size]
        )
    print(f"[{collection_name}] Ingestion complete.")

# --- DB 1: MultiHop-RAG official 609 news articles ---
print("Fetching MultiHop-RAG corpus...")
mh_corpus = load_dataset("yixuantt/MultiHopRAG", "corpus", split="train")
mh_docs = [{"title": r.get("title", ""), "text": r["body"]} for r in mh_corpus]
ingest_to_chroma("chroma_db/multihop_db", "multihop", mh_docs)


# --- DB 2: Targeted Wikipedia pool (SimpleQA + MMLU-Pro) + SATA-BENCH corpus ---
wiki_corpus_path = "data/wiki_corpus.jsonl"
if not os.path.exists(wiki_corpus_path):
    print("Fetching targeted Wikipedia articles for SimpleQA & MMLU-Pro...")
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
                    wiki_docs.append({"title": page.title, "text": page.content})
                except Exception:
                    continue
        except Exception:
            continue

    with open(wiki_corpus_path, "w", encoding="utf-8") as f:
        for d in wiki_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"Saved {len(wiki_docs)} unique Wikipedia articles to {wiki_corpus_path}.")
else:
    print(f"Loading existing Wikipedia corpus from {wiki_corpus_path}...")
    with open(wiki_corpus_path, "r", encoding="utf-8") as f:
        wiki_docs = [json.loads(line) for line in f]

# Merge SATA-BENCH paragraphs into wiki_db
with open("data/sata_corpus.jsonl", "r", encoding="utf-8") as f:
    sata_docs = [json.loads(line) for line in f]

print(f"Merging {len(wiki_docs)} Wikipedia docs + {len(sata_docs)} SATA-BENCH docs into wiki_db...")
ingest_to_chroma("chroma_db/wiki_db", "wiki", wiki_docs + sata_docs)