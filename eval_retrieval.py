"""Retrieval metrics for MultiHop-RAG against the dataset's official evidence list.

Works on any retrieval file in this repo, no LLM needed:
  - v2 / graph / rerank results (`retrieved`: list of dicts with a `[... | Title: X | Source: ...]` header)
  - the v1 baseline (`retrieved_chunks`: list of strings, matched back to the corpus)
  - candidate pools (`candidates`), to see how much headroom a reranker has

Usage:
    python eval_retrieval.py outputs/retrieved_top5.jsonl results/multihop_100_v2_retrieval.jsonl
    python eval_retrieval.py results/multihop_100_v2_pool.jsonl --ks 5,10,20,50
    python eval_retrieval.py results/multihop_100_v2_rerank_top5.jsonl

Metrics (computed over questions that have gold evidence, i.e. not null_query):
    Hit       at least one gold article is retrieved
    Complete  every gold article is retrieved (what a multi-hop question needs)
    Recall    fraction of gold articles retrieved
    MRR       1 / rank of the first chunk from a gold article
"""
import re
import json
import argparse
from collections import defaultdict

SUB_TYPES = ["inference_query", "comparison_query", "temporal_query"]


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def hf_file(filename, local_path=None):
    if local_path:
        return local_path
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id="yixuantt/MultiHopRAG", filename=filename, repo_type="dataset")


def norm_title(t):
    return " ".join((t or "").split())


def norm_text(t):
    return " ".join((t or "").split())


def title_from_header(text):
    m = re.search(r"Title: (.*?) \| Source:", text.split("\n", 1)[0])
    return m.group(1) if m else None


class CorpusMatcher:
    """Maps a bare chunk string (v1 format, no header) back to its article title."""

    def __init__(self, corpus_path=None):
        self.corpus_path = corpus_path
        self.bodies = None

    def title_of(self, chunk):
        if self.bodies is None:
            with open(hf_file("corpus.json", self.corpus_path), "r", encoding="utf-8") as f:
                self.bodies = [(d.get("title", ""), norm_text(d.get("body", ""))) for d in json.load(f)]
        probe = norm_text(chunk)[:200]
        for title, body in self.bodies:
            if probe and probe in body:
                return title
        return None


def ranked_titles(row, matcher):
    """Return the retrieved article titles in rank order (one per chunk)."""
    if "retrieved" in row:
        chunks = row["retrieved"]
    elif "candidates" in row:
        chunks = sorted(row["candidates"], key=lambda c: c.get("score", 0.0), reverse=True)
    else:
        return [matcher.title_of(c) for c in row.get("retrieved_chunks", [])]
    out = []
    for c in chunks:
        t = c.get("title") or title_from_header(c.get("text", ""))
        out.append(t)
    return out


def evaluate(rows, gold, matcher, k):
    agg = defaultdict(lambda: {"n": 0, "hit": 0, "complete": 0, "recall": 0.0, "mrr": 0.0})
    n_chunks = defaultdict(list)
    for row in rows:
        if row.get("dataset", "MultiHop-RAG") != "MultiHop-RAG" or row["id"] not in gold:
            continue
        titles = [norm_title(t) for t in ranked_titles(row, matcher)]
        if k is not None:
            titles = titles[:k]
        st = row.get("sub_type", "unknown")
        n_chunks[st].append(len(titles))
        gs = gold[row["id"]]
        if not gs:
            continue  # null_query: no gold evidence
        found = gs & set(titles)
        rr = 0.0
        for rank, t in enumerate(titles, 1):
            if t in gs:
                rr = 1.0 / rank
                break
        for key in (st, "ALL (non-null)"):
            a = agg[key]
            a["n"] += 1
            a["hit"] += bool(found)
            a["complete"] += len(found) == len(gs)
            a["recall"] += len(found) / len(gs)
            a["mrr"] += rr
    return agg, n_chunks


def main():
    parser = argparse.ArgumentParser(description="MultiHop-RAG retrieval metrics (evidence recall, MRR)")
    parser.add_argument("files", nargs="+", help="retrieval result / pool jsonl files")
    parser.add_argument("--ks", default="all",
                        help="comma-separated cutoffs, e.g. 5,10,20,50 ; 'all' = everything the file returns")
    parser.add_argument("--gold-path", default=None, help="local MultiHopRAG.json (default: download from HF)")
    parser.add_argument("--corpus-path", default=None, help="local corpus.json (only needed for v1-format files)")
    args = parser.parse_args()

    with open(hf_file("MultiHopRAG.json", args.gold_path), "r", encoding="utf-8") as f:
        dataset = json.load(f)

    ks = [None if x.strip() == "all" else int(x) for x in args.ks.split(",")]
    matcher = CorpusMatcher(args.corpus_path)

    for path in args.files:
        rows = [r for r in load_jsonl(path) if r.get("dataset", "MultiHop-RAG") == "MultiHop-RAG"]
        gold = {}
        mismatched = 0
        for r in rows:
            try:
                item = dataset[int(r["id"].rsplit("_", 1)[1])]
            except (ValueError, IndexError):
                continue
            if "question" in r and item.get("query") != r["question"]:
                mismatched += 1
                continue
            gold[r["id"]] = {norm_title(e["title"]) for e in item.get("evidence_list", [])}
        print(f"\n=== {path}  (n={len(rows)}) ===")
        if mismatched:
            print(f"  WARNING: {mismatched} ids do not match the dataset question text and were skipped.")

        for k in ks:
            agg, n_chunks = evaluate(rows, gold, matcher, k)
            label = "all returned" if k is None else f"top-{k}"
            print(f"  [{label}]")
            print(f"    {'subset':<18} {'Hit':>6} {'Complete':>9} {'Recall':>7} {'MRR':>6}   n")
            for key in SUB_TYPES + ["ALL (non-null)"]:
                if key not in agg:
                    continue
                a = agg[key]
                n = a["n"]
                print(f"    {key:<18} {a['hit']/n*100:6.1f} {a['complete']/n*100:9.1f} "
                      f"{a['recall']/n*100:7.1f} {a['mrr']/n:6.3f}  {n:3d}")
            sizes = ", ".join(f"{st}: {sum(v)/len(v):.2f}" for st, v in n_chunks.items())
            print(f"    avg chunks per question -> {sizes}")


if __name__ == "__main__":
    main()
