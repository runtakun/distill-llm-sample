import json
import random
from pathlib import Path

random.seed(42)

OUT = Path("data/prompts.jsonl")
OUT.parent.mkdir(exist_ok=True, parents=True)

TOPICS = [
    ("Python", "Explain the difference between list and tuple with examples."),
    ("Docker", "Write a minimal Dockerfile for a FastAPI app and explain each line."),
    ("Kubernetes", "Explain what a Service is and when to use ClusterIP vs LoadBalancer."),
    ("SQL", "Given a table schema, write a query to get top-N per group."),
    ("Networking", "Explain what TLS does at a high level and why certificates matter."),
    ("SystemDesign", "Design a rate limiter for an API and discuss tradeoffs."),
]

def make_item(i: int):
    topic, instruction = random.choice(TOPICS)
    return {
        "id": f"p{i:05d}",
        "topic": topic,
        "instruction": instruction,
        "constraints": [
            "Be concise but correct",
            "Use bullet points where appropriate.",
        ]
    }

N = 2000
with OUT.open("w", encoding="utf-8") as f:
    for i in range(N):
        f.write(json.dumps(make_item(i), ensure_ascii=False) + "\n")

print(f"Wrote {N} prompts to {OUT}")
