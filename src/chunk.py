"""Split page text into chunks with metadata.

Run from the project root:
    python src/chunk.py

Reads   data/processed/*.jsonl          (made by ingest.py)
Writes  data/processed/chunks.jsonl             book + extra pages (these get indexed)
        data/processed/chunks_solutions.jsonl   answer-key pages (NEVER indexed; grading only)
Settings come from configs/default.yaml (chunk_size, chunk_overlap, min_chars).
Chunks never cross a page, so every chunk has an exact page number.
"""
import json
import re
from collections import Counter
from pathlib import Path

import yaml

PROC = Path("data/processed")
CFG = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
SIZE = int(CFG["chunk_size"])
OVERLAP = int(CFG["chunk_overlap"])
MIN_CHARS = int(CFG["min_chars"])


def clean(text):
    text = text.replace("­", "")                 # soft hyphen
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)       # join words split at line end
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def letter_ratio(s):
    return sum(c.isalpha() for c in s) / max(1, len(s))


def split_long(par, size):
    """Split one very long paragraph at sentence ends, then at spaces."""
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.!?:])\s+", par):
        while len(sent) > size:                         # no sentence end in sight
            cut = sent.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(sent[:cut])
            sent = sent[cut:].lstrip()
        if len(cur) + len(sent) + 1 > size and cur:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        parts.append(cur)
    return parts


def chunk_page(text):
    pars = [p.strip() for p in re.split(r"\n\s*\n", clean(text)) if p.strip()]
    units = []
    for p in pars:
        units.extend(split_long(p, SIZE) if len(p) > SIZE else [p])
    chunks, cur = [], ""
    for u in units:
        if cur and len(cur) + len(u) + 2 > SIZE:
            chunks.append(cur)
            tail = cur[-OVERLAP:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail   # start at a word
            cur = f"{tail}\n\n{u}"
        else:
            cur = f"{cur}\n\n{u}" if cur else u
    if cur:
        chunks.append(cur)
    return chunks


def main():
    files = sorted(p for p in PROC.glob("*.jsonl")
                   if p.name not in ("chunks.jsonl", "chunks_solutions.jsonl"))
    if not files:
        raise SystemExit("No page files in data/processed. Run ingest.py first.")
    out_idx = open(PROC / "chunks.jsonl", "w", encoding="utf-8")
    out_sol = open(PROC / "chunks_solutions.jsonl", "w", encoding="utf-8")
    counts, dropped = Counter(), Counter()
    for f in files:
        for line in open(f, encoding="utf-8"):
            page = json.loads(line)
            for n, text in enumerate(chunk_page(page["text"])):
                if len(text) < MIN_CHARS or letter_ratio(text) < 0.5:
                    dropped[page["book"]] += 1
                    continue
                rec = {"chunk_id": f"{page['book']}_p{page['page']:04d}_{n}",
                       "book": page["book"], "level": page["level"],
                       "kind": page["kind"], "page": page["page"], "text": text}
                (out_sol if page["kind"] == "solution" else out_idx).write(
                    json.dumps(rec, ensure_ascii=False) + "\n")
                counts[(page["book"], page["kind"])] += 1
    out_idx.close()
    out_sol.close()
    print(f"chunk_size={SIZE} overlap={OVERLAP} min_chars={MIN_CHARS}")
    for (book, kind), c in sorted(counts.items()):
        print(f"{c:6d} chunks  {kind:9s} {book}   (dropped {dropped[book]})")
    print(f"total indexed: {sum(c for (b, k), c in counts.items() if k != 'solution')}, "
          f"solutions kept apart: {sum(c for (b, k), c in counts.items() if k == 'solution')}")


if __name__ == "__main__":
    main()
