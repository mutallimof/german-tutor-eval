"""Structure-based chunks for the scanned books (B1, B2, Heilmann), from the OCR text already stored in data/processed.

    python src/extract_ocr.py            # all three books, a few seconds each, no OCR rerun
    python src/extract_ocr.py begegnungen_b1_kursarbeitsbuch

Same chunking rules as extract_clean.py (exercise labels, headings, short sections joined).
Extra cleaning for OCR: running page headers, one-character noise lines, lines that are mostly symbols.
"""
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from extract_clean import (CHAPTER, INSTR, MIN_CHARS, OLD, OUT, ctype_of, letter_ratio, page_to_units, units_to_chunks)

BOOKS = ["begegnungen_b1_kursarbeitsbuch", "erkundungen_b2_kursarbeitsbuch",
         "uebungsgrammatik_grundstufe_heilmann"]
RUNNING = re.compile(r"^(Teil\s*\S{1,2}\s*[-—–|]\s*.{0,60}|Kapitel( \d+)?|Begegnungen( B1\+?)?|Erkundungen( B2)?|\d{1,3}( [A-ZÄÖÜ][\w ]{0,30})?|[A-ZÄÖÜ][\w ]{0,30} \d{1,3})$")
PAGEHEAD = re.compile(r"^(Teil\s*\S{1,2}\s*[-—–]\s*(Übungen|Themen|Wissenswertes).*|\d{1,3}\s*[|I]\s*[a-zäöüß]{6,}|[a-zäöüß]{6,}\s*[|I]\s*\d{1,3})$")
KEEP_SHORT = re.compile(r"^(\d{1,2}[.)]|[a-d]\)|[A-D]\d{1,2}|-|•)$")


def clean_ocr(text):
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            out.append("")
            continue
        if PAGEHEAD.fullmatch(s):
            continue
        if RUNNING.fullmatch(s) and len(s) < 45 and not re.search(r"[.:?!]$", s):
            continue
        alpha = sum(c.isalpha() or c.isdigit() for c in s)
        if len(s) <= 2 and not KEEP_SHORT.match(s):
            continue                                  # o, %, |, ©, S ...
        if len(s) > 2 and alpha / len(s) < 0.45:
            continue                                  # mostly symbols
        out.append(s)
    return "\n".join(out)


def mark_sections(text):
    """Turn instruction lines and short title lines into '## ' headings so the chunker can split there."""
    text = re.sub(r"([a-zäöüß])-\n([a-zäöü])", r"\1\2", text)           # tat-\nsächlich -> tatsächlich
    lines, out = text.split("\n"), []
    for i, s in enumerate(lines):
        prev_blank = i == 0 or not lines[i - 1].strip()
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        is_instr = bool(INSTR.match(s)) and len(s) < 160
        is_title = (prev_blank and nxt and 3 <= len(s) <= 50 and s[0].isupper()
                    and not re.search(r"[.:?!,;]$", s) and not re.search(r"\s{2,}|\d{2,}", s))
        out.append(("## " + s) if (is_instr or is_title) else s)
    return "\n".join(out)


def extract(stem):
    rows = [json.loads(l) for l in open(OLD / f"{stem}.jsonl", encoding="utf-8") if l.strip()]
    recs, dropped, chapter = [], 0, ""
    for r in rows:
        if r.get("kind") == "solution":
            continue
        m = CHAPTER.search(r["text"])
        if m:
            chapter = m.group(1)
        for n, ch in enumerate(units_to_chunks(page_to_units(mark_sections(clean_ocr(r["text"]))))):
            if len(ch["text"]) < MIN_CHARS or letter_ratio(ch["text"]) < 0.5:
                dropped += 1
                continue
            recs.append({"chunk_id": f"{stem}_p{r['page']:04d}_{n}", "book": stem, "level": r["level"],
                         "kind": r["kind"], "page": r["page"], "chapter": chapter, "labels": ch["labels"],
                         "ctype": ctype_of(ch), "text": ch["text"]})
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{stem}_chunks.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    L = [len(r["text"]) for r in recs]
    print(f"{stem}: {len(recs)} chunks (dropped {dropped}), median {int(statistics.median(L))}, max {max(L)}, "
          f"under 200: {sum(x < 200 for x in L)}, types {dict(Counter(r['ctype'] for r in recs))}, "
          f"with labels {sum(bool(r['labels']) for r in recs)}")


if __name__ == "__main__":
    for stem in (sys.argv[1:] or BOOKS):
        extract(stem)
