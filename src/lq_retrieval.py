"""Retrieval on realistic learner questions ("Wann benutze ich dem und den nach in?").

    python src/lq_retrieval.py            # writes logs/lq_retrieval.jsonl (private: it contains book text)

For each public learner question (eval/learner_questions_public.jsonl) the top 5 chunks are saved with book, page,
type and the first 350 characters, so a person (or a judge) can mark which hits teach the rule.
"""
import json
from pathlib import Path

from retrieve import retrieve

Q = Path("eval/learner_questions_public.jsonl")
OUT = Path("logs/lq_retrieval.jsonl")


def main(k=5):
    OUT.parent.mkdir(exist_ok=True)
    rows = [json.loads(l) for l in open(Q, encoding="utf-8") if l.strip()]
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            hits = retrieve(r["question"], k=k, level=r["level"])
            f.write(json.dumps({"id": r["id"], "question": r["question"], "key_points": r["key_points"],
                                "hits": [{"book": h["book"], "page": h["page"], "ctype": h["ctype"],
                                          "text": h["text"][:350]} for h in hits]}, ensure_ascii=False) + "\n")
    print(f"{len(rows)} questions written to {OUT}")


if __name__ == "__main__":
    main()
