"""Day 8.5: look at the chunks yourself and mark each one.

Run from the project root:
    python src/audit_chunks.py              # mark chunks (resumes where you stopped)
    python src/audit_chunks.py --report     # table of good / broken / cut per book
    python src/audit_chunks.py --per-book 10   # smaller sample

For each sampled chunk you see its book, page and text. Type one key:
    g  good      reads cleanly, one topic, usable as an excerpt
    b  broken    mixed columns, junk characters, table salad, missing words
    c  cut       a sentence, exercise or table is cut so the meaning is lost
    s  skip      (stays unmarked)   q  quit and save
A short note after the key is allowed, e.g.  b columns mixed.
Marks are saved after every chunk to data/audit/marks.csv (ignored by git).
The sample is fixed by --seed, so the same chunks come back after a restart.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

CHUNKS = Path("data/processed/chunks.jsonl")
OUT = Path("data/audit/marks.csv")
FIELDS = ["chunk_id", "group", "book", "page", "mark", "note"]
KEYS = {"g": "good", "b": "broken", "c": "cut"}


def group_of(book):
    """Goethe files are small, so they share one group."""
    return "goethe (all)" if book.startswith("goethe_") else book


def load_chunks(path=CHUNKS):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample(chunks, per_book, seed):
    """Same seed -> same sample. per_book chunks from each group."""
    groups = defaultdict(list)
    for c in chunks:
        groups[group_of(c["book"])].append(c)
    rng = random.Random(seed)
    picked = []
    for g in sorted(groups):
        rows = sorted(groups[g], key=lambda c: c["chunk_id"])
        picked += rng.sample(rows, min(per_book, len(rows)))
    return picked


def load_marks(path=OUT):
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {r["chunk_id"]: r for r in csv.DictReader(f)}


def save_marks(marks, path=OUT):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in marks.values():
            w.writerow(r)


def report(marks):
    """Rows: group, n marked, good, broken, cut, share of problems."""
    tab = defaultdict(lambda: {"good": 0, "broken": 0, "cut": 0})
    for r in marks.values():
        if r["mark"] in tab[r["group"]]:
            tab[r["group"]][r["mark"]] += 1
    lines = [f"{'group':44} {'n':>3} {'good':>5} {'broken':>7} {'cut':>4} {'problems':>9}"]
    total = {"good": 0, "broken": 0, "cut": 0}
    for g in sorted(tab):
        t = tab[g]
        n = sum(t.values())
        for k in total:
            total[k] += t[k]
        lines.append(f"{g:44} {n:>3} {t['good']:>5} {t['broken']:>7} {t['cut']:>4} "
                     f"{(t['broken'] + t['cut']) / max(1, n):>8.0%}")
    n = sum(total.values())
    lines.append(f"{'ALL':44} {n:>3} {total['good']:>5} {total['broken']:>7} {total['cut']:>4} "
                 f"{(total['broken'] + total['cut']) / max(1, n):>8.0%}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-book", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()

    marks = load_marks()
    if a.report:
        print(report(marks))
        return

    todo = [c for c in sample(load_chunks(), a.per_book, a.seed) if c["chunk_id"] not in marks]
    total = len(todo) + len(marks)
    print(f"{len(marks)} marked, {len(todo)} to go. Keys: g good, b broken, c cut, s skip, q quit.\n")
    for c in todo:
        print("=" * 72)
        print(f"{c['book']}  | PDF page {c['page']} | {len(c['text'])} chars | {len(marks) + 1}/{total}")
        print("-" * 72)
        print(c["text"])
        print("-" * 72)
        while True:
            ans = input("g / b / c / s / q > ").strip()
            key, note = (ans[:1].lower(), ans[1:].strip())
            if key in KEYS or key in ("s", "q"):
                break
        if key == "q":
            break
        if key == "s":
            continue
        marks[c["chunk_id"]] = {"chunk_id": c["chunk_id"], "group": group_of(c["book"]),
                                "book": c["book"], "page": c["page"],
                                "mark": KEYS[key], "note": note}
        save_marks(marks)
    print("\n" + report(marks))


if __name__ == "__main__":
    main()
