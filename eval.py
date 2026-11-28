import re
import json
import string
from collections import Counter


def normalize(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return " ".join(text.split())


def token_f1(pred, gold):
    p_toks, g_toks = normalize(pred).split(), normalize(gold).split()
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec, rec = num_same / len(p_toks), num_same / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def extract_letters(text, is_multi=False):
    if not text or text.startswith("ERROR:"):
        return []

    # 1. Priority: extract from \boxed{...}
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        letters = re.findall(r"\b([A-J])\b", boxed[-1].upper())
        return sorted(list(set(letters))) if is_multi else (letters[-1:] if letters else [])

    # 2. Check for standalone letter line (e.g., "G" or "A, C, D")
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    for ln in reversed(lines):
        cleaned = re.sub(r"[\*\.\s]+$", "", ln).upper()
        if re.fullmatch(r"[A-J](\s*,\s*[A-J])*", cleaned):
            letters = re.findall(r"[A-J]", cleaned)
            return sorted(list(set(letters))) if is_multi else [letters[0]]

    # 3. Check for explicit "answer is X" / "option is X" patterns
    ans_match = re.findall(
        r"(?:final answer|correct answer|best option|answer)\s*(?:is|:)\s*\*{0,2}([A-J](?:\s*,\s*[A-J])*)\b",
        text,
        flags=re.IGNORECASE,
    )
    if ans_match:
        letters = re.findall(r"\b([A-J])\b", ans_match[-1].upper())
        if letters:
            return sorted(list(set(letters))) if is_multi else [letters[0]]

    # 4. Check if single-choice text starts with an option prefix (e.g., "B. ...")
    if not is_multi:
        start_match = re.match(r"^\*{0,2}([A-J])[\.\)\:]", text.strip())
        if start_match:
            return [start_match.group(1)]

    # 5. Fallback: extract from a short final line to avoid false matches in prose
    target = lines[-1] if lines else text
    if len(target) <= 30:
        found = re.findall(r"\b([A-J])\b", target)
        if not is_multi and found:
            return [found[-1]]
        return sorted(list(set(found)))

    return []


def evaluate_file(path):
    with open(path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    stats = {}
    for r in rows:
        ds = r["dataset"]
        stats.setdefault(ds, {"em": [], "f1": []})
        pred, golds = r["pred"], r["answer"]

        if r["type"] in ["qa", "multihop"]:
            em = max(int(normalize(pred) == normalize(g)) for g in golds)
            f1 = max(token_f1(pred, g) for g in golds)
            stats[ds]["em"].append(em)
            stats[ds]["f1"].append(f1)
        elif r["type"] == "single_choice":
            p_let = extract_letters(pred, is_multi=False)
            em = int(len(p_let) > 0 and p_let[0] == golds[0].upper())
            stats[ds]["em"].append(em)
            stats[ds]["f1"].append(em)
        else:  # multi_choice
            p_set = set(extract_letters(pred, is_multi=True))
            g_set = set([g.upper() for g in golds])
            em = int(p_set == g_set)
            inter = len(p_set & g_set)
            f1 = (2 * inter / (len(p_set) + len(g_set))) if (p_set or g_set) else 0.0
            stats[ds]["em"].append(em)
            stats[ds]["f1"].append(f1)

    print(f"\n=== Results for {path} ===")
    for ds, vals in stats.items():
        avg_em = sum(vals["em"]) / len(vals["em"]) * 100
        avg_f1 = sum(vals["f1"]) / len(vals["f1"]) * 100
        print(f"{ds:15s} | EM/Acc: {avg_em:5.1f}% | F1: {avg_f1:5.1f}% (n={len(vals['em'])})")


for fname in [
    "outputs/llama3_closed.jsonl",
    "outputs/llama3_rag.jsonl",
    "outputs/gemini_closed.jsonl",
]:
    try:
        evaluate_file(fname)
    except FileNotFoundError:
        pass