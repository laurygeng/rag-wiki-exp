"""Rerank the v2 candidate pool with a cross-encoder and select the final context.

Pipeline position:
    retrieve_multihop_v2.py --save-pool results/multihop_100_v2_pool.jsonl
        -> rerank_multihop.py            (this script)
        -> run_multihop_gen.py --retrieval-path <output> --tag <tag>

The output has the same record layout as results/multihop_100_v2_retrieval.jsonl
(`retrieved` is a list of dicts with `text`), so the generation script and the
notebooks can read it without changes. Nothing existing is overwritten.

Cross-encoder scores are cached, so trying another selection rule does not
need the model again:

    python rerank_multihop.py --mode topk --k 5
    python rerank_multihop.py --mode threshold --threshold 0.3 --k-max 10
    python rerank_multihop.py --mode topp --threshold 0.1 --top-p 0.9 --k-max 10
    python rerank_multihop.py --mode minp --min-p-alpha 0.5 --k-max 10
"""
import os
import json
import math
import argparse
from collections import defaultdict

DEFAULT_POOL = "results/multihop_100_v2_pool.jsonl"
DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cand_key(c):
    return c.get("key") or f"{c.get('db_source', 'main')}:{c['chunk_id']}"


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


# ==========================================
# 1. Cross-encoder scoring (with cache)
# ==========================================
def load_score_cache(path, model_name):
    cache = {}
    if path and os.path.exists(path):
        for row in load_jsonl(path):
            if row.get("model") == model_name:
                cache[row["id"]] = row["scores"]
    return cache


def score_pool(samples, model_name, max_length, batch_size, cache_path):
    cache = load_score_cache(cache_path, model_name)
    todo = [
        s for s in samples
        if not all(cand_key(c) in cache.get(s["id"], {}) for c in s["candidates"])
    ]
    if not todo:
        print(f"All rerank scores found in cache ({cache_path}); model not loaded.")
        return cache

    import torch
    from tqdm import tqdm
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    models_dir = os.environ.get("EXISTING_MODELS_DIR")
    print(f"Loading reranker {model_name} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=models_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, cache_dir=models_dir)
    model.to(device).eval()
    if device == "cuda":
        model.half()

    for s in tqdm(todo, desc="Reranking"):
        cands = s["candidates"]
        # longest first, so a batch pads to similar lengths
        order = sorted(range(len(cands)), key=lambda i: len(cands[i]["text"]), reverse=True)
        logits = [0.0] * len(cands)
        for start in range(0, len(order), batch_size):
            idxs = order[start:start + batch_size]
            pairs = [[s["question"], cands[i]["text"]] for i in idxs]
            inputs = tokenizer(
                pairs, padding=True, truncation=True, max_length=max_length, return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                out = model(**inputs).logits.view(-1).float().cpu().tolist()
            for i, v in zip(idxs, out):
                logits[i] = float(v)
        cache[s["id"]] = {cand_key(c): logits[i] for i, c in enumerate(cands)}

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            for s in samples:
                f.write(json.dumps({"id": s["id"], "model": model_name, "scores": cache[s["id"]]}) + "\n")
        print(f"Saved rerank scores to {cache_path}")
    return cache


# ==========================================
# 2. Selection rules
# ==========================================
def apply_doc_cap(ranked, max_per_doc):
    """Split a ranked list into (kept, overflow) with at most max_per_doc chunks per article."""
    if not max_per_doc or max_per_doc <= 0:
        return list(ranked), []
    counts = defaultdict(int)
    kept, overflow = [], []
    for c in ranked:
        if counts[c["doc_idx"]] < max_per_doc:
            kept.append(c)
            counts[c["doc_idx"]] += 1
        else:
            overflow.append(c)
    return kept, overflow


def select(ranked, args):
    """ranked: candidates sorted by rerank logit (desc), each with `rerank_logit` and `rerank_prob`."""
    kept, overflow = apply_doc_cap(ranked, args.max_per_doc)

    if args.mode == "topk":
        # fixed k; like v2, backfill from capped-out chunks if the pool is too small
        return (kept + overflow)[:args.k]

    # dynamic modes: an absolute relevance floor first (this is what allows 0 chunks)
    survivors = [c for c in kept if c["rerank_prob"] >= args.threshold]

    if args.mode == "threshold":
        chosen = survivors
    elif args.mode == "minp":
        # keep chunks whose relevance is at least alpha * best relevance
        best = survivors[0]["rerank_prob"] if survivors else 0.0
        chosen = [c for c in survivors if c["rerank_prob"] >= args.min_p_alpha * best]
    elif args.mode == "topp":
        # nucleus over the survivors: softmax(logit / T), smallest prefix reaching top_p
        chosen = []
        if survivors:
            scaled = [c["rerank_logit"] / args.temperature for c in survivors]
            m = max(scaled)
            exps = [math.exp(x - m) for x in scaled]
            total = sum(exps)
            cum = 0.0
            for c, e in zip(survivors, exps):
                chosen.append(c)
                cum += e / total
                if cum >= args.top_p:
                    break
    else:
        raise ValueError(f"unknown mode: {args.mode}")

    chosen = chosen[:args.k_max]
    if len(chosen) < args.k_min:
        chosen = kept[:args.k_min]
    return chosen


def default_tag(args):
    if args.mode == "topk":
        tag = f"rerank_top{args.k}"
    elif args.mode == "threshold":
        tag = f"rerank_thr{args.threshold:g}"
    elif args.mode == "minp":
        tag = f"rerank_minp{args.min_p_alpha:g}_thr{args.threshold:g}"
    else:
        tag = f"rerank_topp{args.top_p:g}_t{args.temperature:g}_thr{args.threshold:g}"
    if args.max_per_doc != 2:  # 2 is the v2 default; other caps get their own file name
        tag += f"_cap{args.max_per_doc}"
    return tag


def main():
    parser = argparse.ArgumentParser(description="Cross-encoder reranking for the MultiHop-RAG v2 candidate pool")
    parser.add_argument("--pool", default=DEFAULT_POOL, help="candidate pool from retrieve_multihop_v2.py --save-pool")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-length", type=int, default=1024, help="max tokens per (question, chunk) pair")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--scores-cache", default=None, help="default: <pool>.rerank_scores.jsonl")
    parser.add_argument("--mode", choices=["topk", "threshold", "topp", "minp"], default="topk")
    parser.add_argument("--k", type=int, default=5, help="[topk] number of chunks")
    parser.add_argument("--threshold", type=float, default=0.0,
                        help="[threshold/topp/minp] keep chunks with sigmoid(logit) >= this")
    parser.add_argument("--top-p", type=float, default=0.9, help="[topp] cumulative probability mass")
    parser.add_argument("--temperature", type=float, default=1.0, help="[topp] softmax temperature on logits")
    parser.add_argument("--min-p-alpha", type=float, default=0.5, help="[minp] keep prob >= alpha * best prob")
    parser.add_argument("--k-min", type=int, default=0, help="[dynamic modes] always return at least this many")
    parser.add_argument("--k-max", type=int, default=10, help="[dynamic modes] never return more than this")
    parser.add_argument("--max-per-doc", type=int, default=2,
                        help="max chunks per article (same cap as v2); 0 disables")
    parser.add_argument("--output", default=None, help="default: results/multihop_100_v2_<tag>.jsonl")
    args = parser.parse_args()

    samples = load_jsonl(args.pool)
    print(f"Loaded candidate pools for {len(samples)} questions from {args.pool} "
          f"(avg {sum(len(s['candidates']) for s in samples) / max(1, len(samples)):.1f} candidates).")

    cache_path = args.scores_cache or (os.path.splitext(args.pool)[0] + ".rerank_scores.jsonl")
    scores = score_pool(samples, args.model, args.max_length, args.batch_size, cache_path)

    tag = default_tag(args)
    output_path = args.output or f"results/multihop_100_v2_{tag}.jsonl"
    if os.path.abspath(output_path) == os.path.abspath("results/multihop_100_v2_retrieval.jsonl"):
        raise SystemExit("Refusing to overwrite the v2 retrieval results; choose another --output.")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    n_by_type = defaultdict(list)
    with open(output_path, "w", encoding="utf-8") as out_f:
        for s in samples:
            ranked = []
            for c in s["candidates"]:
                logit = scores[s["id"]][cand_key(c)]
                ranked.append({**c, "rerank_logit": logit, "rerank_prob": sigmoid(logit)})
            ranked.sort(key=lambda c: c["rerank_logit"], reverse=True)

            chosen = select(ranked, args)
            retrieved = [
                {
                    "chunk_id": c["chunk_id"],
                    "doc_idx": c["doc_idx"],
                    "db_source": c.get("db_source", ""),
                    "retrieval_stage": c.get("retrieval_stage", ""),
                    "title": c.get("title", ""),
                    "score": c["rerank_prob"],
                    "rerank_logit": c["rerank_logit"],
                    "hybrid_score": c.get("score"),
                    "in_v2_top5": c.get("in_v2_top5", False),
                    "text": c["text"],
                }
                for c in chosen
            ]
            n_by_type[s.get("sub_type", "")].append(len(retrieved))
            record = {
                "id": s["id"],
                "dataset": s.get("dataset", "MultiHop-RAG"),
                "type": s.get("type", "multihop"),
                "sub_type": s.get("sub_type", ""),
                "question": s["question"],
                "answer": s["answer"],
                "used_dbs": sorted({c["db_source"] for c in retrieved if c["db_source"]}),
                "mentioned_sources": s.get("mentioned_sources", []),
                "rerank": {
                    "model": args.model,
                    "mode": args.mode,
                    "tag": tag,
                    "pool_size": len(s["candidates"]),
                    "top1_prob": ranked[0]["rerank_prob"] if ranked else None,
                },
                "retrieved": retrieved,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nDone! Saved to {output_path}  (tag: {tag})")
    print("Average chunks returned per question:")
    for st, ns in n_by_type.items():
        print(f"  - {st or 'unknown'}: {sum(ns) / len(ns):.2f} (min {min(ns)}, max {max(ns)})")


if __name__ == "__main__":
    main()
