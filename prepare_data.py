import os
import json
import random
from datasets import load_dataset
import re

os.makedirs("data", exist_ok=True)
SEED = 42
random.seed(SEED)

all_samples = []

# 1. SimpleQA (Single-hop short QA - 100 samples)
print("Loading SimpleQA...")
ds_simple = load_dataset("basicv8vc/SimpleQA", split="test")
indices = random.sample(range(len(ds_simple)), 100)
for idx in indices:
    row = ds_simple[idx]
    all_samples.append({
        "id": f"simpleqa_{idx}",
        "dataset": "SimpleQA",
        "type": "qa",
        "question": row["problem"],
        "options": [],
        "answer": [row["answer"]],
        "db_name": "wiki_db"
    })

# 2. MultiHop-RAG (Multi-hop QA - 25 per query type, 100 samples total)
print("Loading MultiHop-RAG...")
ds_mh = load_dataset("yixuantt/MultiHopRAG", "MultiHopRAG", split="train")
by_type = {}
for idx, row in enumerate(ds_mh):
    qtype = row.get("question_type", "other")
    by_type.setdefault(qtype, []).append((idx, row))

for qtype, items in by_type.items():
    chosen = random.sample(items, min(25, len(items)))
    for idx, row in chosen:
        all_samples.append({
            "id": f"multihop_{idx}",
            "dataset": "MultiHop-RAG",
            "type": "multihop",
            "sub_type": qtype,
            "question": row["query"],
            "options": [],
            "answer": [row["answer"]],
            "db_name": "multihop_db"
        })

# 3. MMLU-Pro (Single-choice - 25 per knowledge-heavy category, 100 samples total)
print("Loading MMLU-Pro...")
ds_mmlu = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
target_cats = ["history", "law", "biology", "economics"]
for cat in target_cats:
    cat_items = [(i, r) for i, r in enumerate(ds_mmlu) if r["category"] == cat]
    chosen = random.sample(cat_items, min(25, len(cat_items)))
    for idx, row in chosen:
        all_samples.append({
            "id": f"mmlupro_{idx}",
            "dataset": "MMLU-Pro",
            "type": "single_choice",
            "sub_type": cat,
            "question": row["question"],
            "options": row["options"],
            "answer": [row["answer"]],
            "db_name": "wiki_db"
        })

# 4. SATA-BENCH (Multi-choice / Select-All-That-Apply - 100 samples)
print("Loading SATA-BENCH...")
ds_sata = load_dataset("sata-bench/SATA-BENCH", split="train")

def clean_html(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"^(Multi Label Question:|Paragraph:)\s*", "", text.strip())
    return " ".join(text.split())

# Save all SATA-BENCH paragraphs as a local corpus for retrieval
sata_corpus_path = "data/sata_corpus.jsonl"
with open(sata_corpus_path, "w", encoding="utf-8") as f:
    for idx, row in enumerate(ds_sata):
        f.write(json.dumps({
            "title": f"sata_doc_{idx}",
            "text": clean_html(row["paragraph"])
        }, ensure_ascii=False) + "\n")
print(f"Saved {len(ds_sata)} SATA-BENCH paragraphs to {sata_corpus_path}.")

letters = "ABCDEFGHIJ"
indices = random.sample(range(len(ds_sata)), min(100, len(ds_sata)))
for idx in indices:
    row = ds_sata[idx]
    ans_list = list(dict.fromkeys(row["answer groups"]))
    dist_list = [d for d in dict.fromkeys(row["distractor groups"]) if d not in ans_list]

    # Cap total options at 10 (A-J) while keeping all correct answers
    max_dist = max(0, 10 - len(ans_list))
    combined = ans_list + dist_list[:max_dist]
    random.shuffle(combined)

    correct_letters = [letters[i] for i, opt in enumerate(combined) if opt in ans_list]
    all_samples.append({
        "id": f"sata_{idx}",
        "dataset": "SATA-BENCH",
        "type": "multi_choice",
        "question": clean_html(row["question"]),
        "options": combined,
        "answer": correct_letters,
        "db_name": "wiki_db"
    })

output_path = "data/benchmark_400.jsonl"
with open(output_path, "w", encoding="utf-8") as f:
    for item in all_samples:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"Done. Saved {len(all_samples)} samples to {output_path}.")