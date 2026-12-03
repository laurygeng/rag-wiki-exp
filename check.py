import json
from collections import defaultdict

path = "results/multihop_100_graph_retrieval.jsonl"
rows = [json.loads(line) for line in open(path, encoding="utf-8")]

by_type = defaultdict(list)
for r in rows:
    by_type[r.get("sub_type", "unknown")].append(r)

print(f"Total samples: {len(rows)}")
for st, items in by_type.items():
    hop_added_counts = []
    top1_scores = []
    for it in items:
        seeds = set(it.get("seed_ids", []))
        final_ids = [c["chunk_id"] for c in it.get("retrieved", [])]
        hop_added_counts.append(len(set(final_ids) - seeds))
        if it.get("retrieved"):
            top1_scores.append(it["retrieved"][0].get("score", 0.0))
    avg_hop = sum(hop_added_counts) / max(1, len(hop_added_counts))
    avg_top1 = sum(top1_scores) / max(1, len(top1_scores))
    print(f"  [{st}] n={len(items)} | avg_hop_in_top5={avg_hop:.2f} | avg_top1_score={avg_top1:.4f}")

print("\n--- Sample inspection (first 2 items) ---")
for it in rows[:2]:
    print(f"\nID: {it['id']} | Type: {it['sub_type']} | Answer: {it['answer']}")
    print(f"Q: {it['question']}")
    for idx, c in enumerate(it.get("retrieved", [])[:3], 1):
        first_line = c["text"].splitlines()[0] if c.get("text") else ""
        print(f"  Top-{idx} (score={c.get('score', 0):.4f}, id={c['chunk_id']}): {first_line}")