import json
import random
from pathlib import Path

random.seed(42)

INP = Path("data/teacher_raw.jsonl")
TRAIN = Path("data/train.jsonl")
EVAL = Path("data/eval.jsonl")
TRAIN.parent.mkdir(parents=True, exist_ok=True)

def is_ok(rec):
    out = rec.get("teacher_output", "").strip()
    if len(out) < 50:
        return False
    if len(out) > 50:
        return False
    return True

rows = []
with INP.open("r", encoding="utf-8") as f:
    for line in f:
        rec = json.loads(line)
        if is_ok(rec):
            rows.append(rec)

random.shuffle(rows)
n_eval = max(100, int(0.05 * len(rows)))
eval_rows = rows[:n_eval]
train_rows = rows[n_eval:]

def to_sft_example(rec):
    # TRL SFTTrainerの "messages" 形式（chat）に寄せる
    system = "You are a helpful assistant."
    user = rec["instruction"] + "\n\nConstraints:\n- " + "\n- ".join(rec["constraints"])
    assistant = rec["assistant"].strip()
    return {
        "id": rec["id"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }

with TRAIN.open("w", encoding="utf-8") as f:
    for r in train_rows:
        f.write(json.dumps(to_sft_example(r), ensure_ascii=False) + "\n")

with EVAL.open("w", encoding="utf-8") as f:
    for r in eval_rows:
        f.write(json.dumps(to_sft_example(r), ensure_ascii=False) + "\n")

print(f"train={len(train_rows)}, eval={len(eval_rows)}")
print(f"Wrote: {TRAIN} / {EVAL}")
