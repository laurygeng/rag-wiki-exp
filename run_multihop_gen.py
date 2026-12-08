import os
import re
import argparse
import string
import json
from collections import Counter, defaultdict
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# ==========================================
# 运行配置开关（按需开启）
# ==========================================
# 可选命令行参数：不传任何参数时，输入、输出文件名与行为都和原来完全一致。
# 例：python run_multihop_gen.py --retrieval-path results/multihop_100_v2_rerank_top5.jsonl --tag v2_rerank_top5 --skip-closed
_parser = argparse.ArgumentParser(description="MultiHop-RAG generation + EM/F1")
_parser.add_argument("--retrieval-path", default="results/multihop_100_v2_retrieval.jsonl",
                     help="检索结果 jsonl（v2 或 rerank 的输出）")
_parser.add_argument("--tag", default="v2",
                     help="RAG 输出文件名里的标记：outputs/<model>_multihop_<tag>_rag.jsonl")
_parser.add_argument("--skip-closed", action="store_true",
                     help="跳过 closed-book（已有结果时不必重跑，也避免覆盖）")
_args = _parser.parse_args()

INPUT_RETRIEVAL_PATH = _args.retrieval_path
RAG_TAG = _args.tag
OUTPUT_DIR = "outputs"

RUN_LLAMA_CLOSED = not _args.skip_closed     # Llama-3 裸考 (Closed-book)
RUN_LLAMA_RAG = True        # Llama-3 + 混合检索 (V2 RAG)
RUN_GEMINI_CLOSED = False   # Gemini 裸考（需要 GEMINI_API_KEY）
RUN_GEMINI_RAG = False      # Gemini + 混合检索（可选对比）

MODELS_DIR = os.environ.get("EXISTING_MODELS_DIR", os.path.expanduser("~/.cache/huggingface"))
LLAMA_MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(INPUT_RETRIEVAL_PATH, "r", encoding="utf-8") as f:
    samples = [json.loads(line) for line in f if line.strip()]
print(f"Loaded {len(samples)} MultiHop-RAG samples from {INPUT_RETRIEVAL_PATH}.")


# ==========================================
# 1. MultiHop-RAG 专用 Prompt Builder
# ==========================================
def build_prompt(item, use_rag=False):
    q = item["question"]

    if use_rag:
        # 兼容新格式 item["retrieved"] (dict列表) 与旧格式 item["retrieved_chunks"] (str列表)
        if "retrieved" in item:
            chunks = [c["text"] for c in item["retrieved"]]
        else:
            chunks = item.get("retrieved_chunks", [])

        joined = "\n\n".join([f"[Doc {i+1}]\n{c}" for i, c in enumerate(chunks)])
        return (
            "You are a precise question-answering assistant. Answer the question based ONLY on the provided context.\n"
            "Rules:\n"
            "1. Output ONLY the concise final answer (a name, entity, 'Yes', 'No', or a short phrase) with no explanation.\n"
            "2. If the context does not contain enough information to verify the answer, output exactly: Insufficient information.\n\n"
            f"Context:\n{joined}\n\n"
            f"Question: {q}\n"
            "Answer:"
        )
    else:
        return (
            "Answer the following question concisely in a few words only (a name, entity, 'Yes', 'No', or a short phrase), without explanation.\n"
            "If you do not have enough information to answer, output exactly: Insufficient information.\n\n"
            f"Question: {q}\n"
            "Answer:"
        )


# ==========================================
# 2. 内置 EM / F1 评测函数（按子题型拆解）
# ==========================================
def normalize_answer(s: str) -> str:
    s = s.lower().strip()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def compute_f1(pred: str, gold: str) -> float:
    pred_toks = normalize_answer(pred).split()
    gold_toks = normalize_answer(gold).split()
    if not pred_toks or not gold_toks:
        return float(pred_toks == gold_toks)
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return 2 * precision * recall / (precision + recall)


def evaluate_predictions(jsonl_path: str):
    with open(jsonl_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    by_type = defaultdict(list)
    all_em, all_f1 = [], []

    for r in rows:
        pred = r.get("pred", "")
        golds = r.get("answer", [])
        if isinstance(golds, str):
            golds = [golds]

        em = max(float(normalize_answer(pred) == normalize_answer(g)) for g in golds) if golds else 0.0
        f1 = max(compute_f1(pred, g) for g in golds) if golds else 0.0
        all_em.append(em)
        all_f1.append(f1)
        by_type[r.get("sub_type", "unknown")].append((em, f1))

    print(f"\n=== Evaluation: {jsonl_path} (n={len(rows)}) ===")
    print(f"  [OVERALL]          EM: {sum(all_em)/len(all_em)*100:5.2f}% | F1: {sum(all_f1)/len(all_f1)*100:5.2f}%")
    for st in ["inference_query", "comparison_query", "temporal_query", "null_query"]:
        if st in by_type:
            ems = [x[0] for x in by_type[st]]
            f1s = [x[1] for x in by_type[st]]
            print(f"  [{st:<16}] EM: {sum(ems)/len(ems)*100:5.2f}% | F1: {sum(f1s)/len(f1s)*100:5.2f}% (n={len(ems)})")


# ==========================================
# 3. 本地 Meta-Llama-3-8B-Instruct 推理
# ==========================================
generated_files = []

if RUN_LLAMA_CLOSED or RUN_LLAMA_RAG:
    print(f"\nLoading local {LLAMA_MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(
        LLAMA_MODEL_ID,
        cache_dir=MODELS_DIR,
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        LLAMA_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        cache_dir=MODELS_DIR,
        local_files_only=True,
    )

    def run_llama(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

    llama_modes = []
    if RUN_LLAMA_CLOSED:
        llama_modes.append(("llama3_multihop_closed", False))
    if RUN_LLAMA_RAG:
        llama_modes.append((f"llama3_multihop_{RAG_TAG}_rag", True))

    for mode, use_rag in llama_modes:
        out_file = os.path.join(OUTPUT_DIR, f"{mode}.jsonl")
        print(f"\nRunning {mode}...")
        with open(out_file, "w", encoding="utf-8") as f:
            for item in tqdm(samples):
                pred = run_llama(build_prompt(item, use_rag=use_rag))
                res = {
                    "id": item["id"],
                    "dataset": item.get("dataset", "MultiHop-RAG"),
                    "sub_type": item.get("sub_type", ""),
                    "used_dbs": item.get("used_dbs", []),
                    "answer": item["answer"],
                    "pred": pred,
                }
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
        generated_files.append(out_file)


# ==========================================
# 4. Gemini 对比基线（可选）
# ==========================================
if RUN_GEMINI_CLOSED or RUN_GEMINI_RAG:
    from google import genai
    client = genai.Client()

    gemini_modes = []
    if RUN_GEMINI_CLOSED:
        gemini_modes.append(("gemini_multihop_closed", False))
    if RUN_GEMINI_RAG:
        gemini_modes.append((f"gemini_multihop_{RAG_TAG}_rag", True))

    for mode, use_rag in gemini_modes:
        out_file = os.path.join(OUTPUT_DIR, f"{mode}.jsonl")
        print(f"\nRunning {mode}...")
        with open(out_file, "w", encoding="utf-8") as f:
            for item in tqdm(samples):
                try:
                    resp = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=build_prompt(item, use_rag=use_rag),
                    )
                    pred = resp.text.strip()
                except Exception as e:
                    pred = f"ERROR: {e}"
                res = {
                    "id": item["id"],
                    "dataset": item.get("dataset", "MultiHop-RAG"),
                    "sub_type": item.get("sub_type", ""),
                    "used_dbs": item.get("used_dbs", []),
                    "answer": item["answer"],
                    "pred": pred,
                }
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
        generated_files.append(out_file)


# ==========================================
# 5. 自动打印所有刚跑完的评测结果
# ==========================================
for path in generated_files:
    evaluate_predictions(path)

print("\nAll MultiHop-RAG generation & evaluation runs completed.")