import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests
from tqdm import tqdm

PROMPTS = Path("data/prompts.jsonl")
OUT = Path("data/teacher_raw.jsonl")
OUT.parent.mkdir(parents=True, exist_ok=True)

VLLM_BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000")
TEACHER_MODEL = os.environ.get("TEACHER_MODEL", "Qwen/Qwen2.5-32B-Instruct")

TEMPERATURE = float(os.environ.get("GEN_TEMPERATURE", "0.4"))
TOP_P = float(os.environ.get("GEN_TOP_P", "0.9"))
MAX_TOKENS = int(os.environ.get("GEN_MAX_TOKENS", "512"))

TIMEOUT = int(os.environ.get("HTTP_TIMEOUT_SEC", "300"))
RETRY = int(os.environ.get("HTTP_RETRY", "5"))

def build_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    system = "You are a helpful assistant."
    user = item["instruction"] + "\n\nConstraints:\n- " + "\n- ".join(item["constraints"])
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

def post_chat(messages: list[dict[str, str]]) -> str:
    url = urljoin(VLLM_BASE_URL,  "/v1/chat/completions")
    payload = {
        "model": TEACHER_MODEL,
        "messages": messages,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
    }

    last_err = None
    for i in range(RETRY):
        try:
            r = requests.post(url, json=payload, timeout=TIMEOUT)
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["content"].strip()
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** i, 10))

    raise RuntimeError(f"vLLM request failed after {RETRY} retries: {last_err}")

def main():
    items = []
    with open(PROMPTS, "r", encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))

    with OUT.open("w", encoding="utf-8") as f:
        for item in tqdm(items, desc="Teacher via vLLM HTTP"):
            msgs = build_messages(item)
            text = post_chat(msgs)
            rec = {
                "id": item["id"],
                "topic": item["topic"],
                "instruction": item["instruction"],
                "constraints": item["constraints"],
                "teacher_output": text,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote teacher generations -> {OUT}")

if __name__ == "__main__":
    main()
