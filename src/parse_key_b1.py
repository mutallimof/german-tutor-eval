"""B1: pair answer-key entries (from the separate key PDF) with the exercise pages of the B1 book.

    python src/parse_key_b1.py <key.pdf>        # writes data/private_eval/key_matched_b1.json (private)
Key entries come in book order (Kapitel, then A.., B.., C..); the circled labels found by label_ocr.py come in
page order. Both are walked in order and a key entry is given the next page that carries the same label.
"""
import json
import re
import sys

import pymupdf

LABEL_RE = re.compile(r"(?m)^\s*([A-D]\d{1,2})\b[ \t]*")


def parse_key(pdf):
    doc = pymupdf.open(pdf)
    text = "\n".join(p.get_text() for p in doc)
    parts = re.split(r"(?m)^\s*Kapitel\s+(\d{1,2})\s*$", text)
    entries = []
    for i in range(1, len(parts), 2):
        chap, body = parts[i], parts[i + 1]
        marks = list(LABEL_RE.finditer(body))
        for j, m in enumerate(marks):
            end = marks[j + 1].start() if j + 1 < len(marks) else len(body)
            entries.append({"chapter": chap, "label": m.group(1), "key": re.sub(r"\s+", " ", body[m.end():end]).strip()})
    return entries


def repair(labels_by_page):
    """Fix digit slips (A23 for A25, A2 for A26) by preferring the label that continues the running sequence."""
    seq, last = [], {}
    for p in sorted(labels_by_page, key=int):
        for lab in labels_by_page[p]:
            if not lab:
                seq.append((int(p), ""))
                continue
            letter, n = lab[0], int(lab[1:])
            prev = last.get(letter)
            fixed = lab
            if prev is not None and n != prev + 1:
                cands = {f"{letter}{prev + 1}", f"{letter}{prev + 2}"}
                for c in cands:
                    d = [a != b for a, b in zip(c[1:], lab[1:])]
                    if len(c) == len(lab) and sum(d) == 1 or (len(c) == len(lab) + 1 and c.startswith(lab)):
                        fixed = c
                        break
            if fixed[0] in "ABCD" and fixed[1:].isdigit():
                last[fixed[0]] = int(fixed[1:]) if int(fixed[1:]) < 60 else last.get(fixed[0])
            if fixed[1:] == "1" and fixed[0] == "A":
                last = {"A": 1}          # a new chapter starts with A1
            seq.append((int(p), fixed))
    return seq


def align(entries, seq):
    pos, out = 0, []
    for e in entries:
        hit = None
        for k in range(pos, min(pos + 40, len(seq))):
            if seq[k][1] == e["label"]:
                hit = k
                break
        if hit is None:
            out.append({**e, "page": None})
        else:
            out.append({**e, "page": seq[hit][0]})
            pos = hit + 1
    return out


if __name__ == "__main__":
    entries = parse_key(sys.argv[1])
    labels = json.load(open("data/processed_v2/labels_b1.json", encoding="utf-8"))
    seq = repair(labels)
    res = align(entries, seq)
    json.dump(res, open("data/private_eval/key_matched_b1.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ok = [r for r in res if r["page"]]
    print(len(entries), "key entries,", len(ok), "placed on a page")
    for r in res[:12]:
        print(r["chapter"], r["label"], "->", r["page"], "|", r["key"][:60])
