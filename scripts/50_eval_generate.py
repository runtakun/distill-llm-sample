import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

EVAL_PATH = Path("data/eval.jsonl")
OUT_DIR = Path("outputs/eval")
OUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
FINETUNED_DIR = "outputs/student_qlora"

def load(model_id_or_path):
    tok = AutoTokenizer.from_pretrained(model_id_or_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id_or_path,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    mdl.eval()
    return tok, mdl

@torch.no_grad()
def generate(tok, mdl, messages, max_new_tokens=256):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(mdl.device)
    out = mdl.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
    )
    gen = tok.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    return gen.strip()

def main():
    tok_base, mdl_base = load(BASE_MODEL)
    tok_ft, mdl_ft = load(FINETUNED_DIR)

    rows = []
    with EVAL_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))

    out_file = OUT_DIR / "comparisons.jsonl"
    with out_file.open("w", encoding="utf-8") as f:
        for r in rows[:50]:  # サンプルなので50件だけ
            msgs = r["messages"][:2]  # system+userのみ投入
            base = generate(tok_base, mdl_base, msgs)
            ft = generate(tok_ft, mdl_ft, msgs)
            rec = {
                "id": r["id"],
                "prompt_user": msgs[1]["content"],
                "base": base,
                "finetuned": ft,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Wrote -> {out_file}")

if __name__ == "__main__":
    main()