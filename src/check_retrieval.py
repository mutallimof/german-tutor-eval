"""Quick retrieval check: 10 questions, does a sensible chunk come back in the top 5?

    python src/check_retrieval.py

A question PASSES if its keyword appears in at least one of the top 5 chunks.
That is a rough first check only. Open the printed pages in the PDF to judge them properly.
Do not fix anything yet: just write down which questions failed.
Writes logs/retrieval_check.csv (private, git-ignored).
"""
import csv
from pathlib import Path

from retrieve import retrieve

QUESTIONS = [
    # (question, level filter, keyword that should appear in a good chunk)
    ("Wie konjugiert man das Verb sein?", "A1", "sein"),
    ("Wann benutzt man den Dativ?", "A2", "Dativ"),
    ("Was sind Wechselpräpositionen?", "A2", "Wechselpräpositionen"),
    ("Wie bildet man das Perfekt?", "A2", "Partizip"),
    ("Wo steht das Verb im Nebensatz?", "A2", "Nebensatz"),
    ("Wie dekliniert man Adjektive nach dem bestimmten Artikel?", "A2", "Adjektiv"),
    ("Wann benutzt man weil und wann denn?", "A2", "weil"),
    ("Wie funktionieren Relativsätze?", "B1", "Relativ"),
    ("Was ist das Passiv und wie bildet man es?", "B1", "Passiv"),
    ("Wofür braucht man den Konjunktiv II?", "B1", "Konjunktiv"),
]


def main(k=5):
    Path("logs").mkdir(exist_ok=True)
    rows, passed = [], 0
    for q, level, kw in QUESTIONS:
        hits = retrieve(q, k=k, level=level)
        ok = any(kw.lower() in h["text"].lower() for h in hits)
        passed += ok
        print(f"\n{'PASS' if ok else 'FAIL'}  [{level}] {q}   (keyword: {kw})")
        for i, h in enumerate(hits, 1):
            print(f"   {i}. {h['book']} p.{h['page']}  score {h['score']}  "
                  f"{h['text'][:90].replace(chr(10), ' ')}")
        rows.append({"question": q, "level": level, "keyword": kw, "pass": ok,
                     "top_pages": "; ".join(f"{h['book']} p.{h['page']}" for h in hits)})
    with open("logs/retrieval_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{passed}/{len(QUESTIONS)} questions passed. Details: logs/retrieval_check.csv")


if __name__ == "__main__":
    main()
