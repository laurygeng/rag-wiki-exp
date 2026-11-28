import os
import json
import torch
import chromadb
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from google import genai

os.makedirs("outputs", exist_ok=True)
MODELS_DIR = os.environ["EXISTING_MODELS_DIR"]
TOP_K = 5

with open("data/benchmark_400.jsonl", "r", encoding="utf-8") as f:
    samples = [json.loads(line) for line in f]

# ==========================================
# Phase 1: Dense Retrieval (Top-5) & Save
# ==========================================
retrieved_path = "outputs/retrieved_top5.jsonl"
if not os.path.exists(retrieved_path):
    print("Running dense retrieval (Top-5)...")
    embed_model = SentenceTransformer(
        "BAAI/bge-large-en-v1.5",
        device="cuda",
        cache_folder=MODELS_DIR,
        local_files_only=True
    )
    db_mh = chromadb.PersistentClient(path="chroma_db/multihop_db").get_collection("multihop")
    db_wiki = chromadb.PersistentClient(path="chroma_db/wiki_db").get_collection("wiki")

    for item in tqdm(samples):
        query_content = item["question"]
        if item.get("options"):
            query_content += " Options: " + ", ".join(item["options"])
        q_text = "Represent this sentence for searching relevant passages: " + query_content
        q_emb = embed_model.encode(q_text, normalize_embeddings=True).tolist()
        col = db_mh if item["db_name"] == "multihop_db" else db_wiki
        res = col.query(query_embeddings=[q_emb], n_results=TOP_K)
        item["retrieved_chunks"] = res["documents"][0]

    with open(retrieved_path, "w", encoding="utf-8") as f:
        for item in samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    del embed_model
    torch.cuda.empty_cache()
else:
    print(f"Loading cached retrieval results from {retrieved_path}...")
    with open(retrieved_path, "r", encoding="utf-8") as f:
        samples = [json.loads(line) for line in f]

# ==========================================
# Prompt Builder
# ==========================================
def build_prompt(item, use_rag=False):
    context_str = ""
    if use_rag:
        joined = "\n\n".join([f"[Doc {i+1}] {c}" for i, c in enumerate(item["retrieved_chunks"])])
        context_str = f"Use the following retrieved context to answer the question.\n\nContext:\n{joined}\n\n"

    q = item["question"]
    if item["type"] in ["qa", "multihop"]:
        inst = "Answer the question concisely in a few words only, without explanation."
        return f"{context_str}Question: {q}\n{inst}\nAnswer:"
    elif item["type"] == "single_choice":
        letters = "ABCDEFGHIJ"
        opts = "\n".join([f"{letters[i]}. {o}" for i, o in enumerate(item["options"])])
        inst = "Select the single best option. Output ONLY the single option letter (e.g., A)."
        return f"{context_str}Question: {q}\nOptions:\n{opts}\n{inst}\nAnswer:"
    else:  # multi_choice
        letters = "ABCDEFGHIJ"
        opts = "\n".join([f"{letters[i]}. {o}" for i, o in enumerate(item["options"])])
        inst = "Select ALL correct options. Output ONLY the letters separated by commas (e.g., A, C)."
        return f"{context_str}Question: {q}\nOptions:\n{opts}\n{inst}\nAnswer:"

# ==========================================
# Phase 2: Local Meta-Llama-3-8B-Instruct
# ==========================================
print("Loading local Meta-Llama-3-8B-Instruct (read-only)...")
model_id = "meta-llama/Meta-Llama-3-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(
    model_id,
    cache_dir=MODELS_DIR,
    local_files_only=True
)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    cache_dir=MODELS_DIR,
    local_files_only=True
)

def run_llama(prompt):
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

for mode, use_rag in [("llama3_closed", False), ("llama3_rag", True)]:
    out_file = f"outputs/{mode}.jsonl"
    print(f"Running {mode}...")
    with open(out_file, "w", encoding="utf-8") as f:
        for item in tqdm(samples):
            pred = run_llama(build_prompt(item, use_rag=use_rag))
            res = {
                "id": item["id"],
                "dataset": item["dataset"],
                "type": item["type"],
                "answer": item["answer"],
                "pred": pred
            }
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

# ==========================================
# Phase 3: Closed-Source Baseline (Gemini)
# ==========================================
print("Running Gemini (closed-book)...")
client = genai.Client()
with open("outputs/gemini_closed.jsonl", "w", encoding="utf-8") as f:
    for item in tqdm(samples):
        try:
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=build_prompt(item, use_rag=False)
            )
            pred = resp.text.strip()
        except Exception as e:
            pred = f"ERROR: {e}"
        res = {
            "id": item["id"],
            "dataset": item["dataset"],
            "type": item["type"],
            "answer": item["answer"],
            "pred": pred
        }
        f.write(json.dumps(res, ensure_ascii=False) + "\n")

print("All baseline runs completed.")