"""Re-read one book PDF with reading-order Markdown extraction and cut it by structure.

Run from the project root (needs: pip install "pymupdf4llm<2"):
    python src/extract_clean.py data/raw/books/A2/begegnungen_a2_kursarbeitsbuch.pdf
    python src/extract_clean.py <pdf> --first 60 --last 70      # quick test on some pages

Writes data/processed_v2/<book>_chunks.jsonl (nothing in data/processed is touched).
Each chunk keeps the old fields (chunk_id, book, level, kind, page, text) plus:
    chapter   last "Kapitel N" seen on or before this page ("" if none yet)
    labels    exercise labels in the chunk, e.g. ["A21", "A22"]
    ctype     exercise | explanation | text
Chunks start at headings and exercise labels, not every 1000 characters.
Answer-key pages (kind "solution" in the old page file) are skipped.
"""
import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

OLD = Path("data/processed")
OUT = Path("data/processed_v2")
MIN_SEC = 350      # a section shorter than this is joined with the next one
MAX_CHUNK = 1400   # never grow a chunk beyond this when joining
PACK = 1200        # target size when one section is too long and must be split
MIN_CHARS = 80

LABEL = re.compile(r"^\s*([A-D](?:\d{1,2}|\dO))\b(?!\s*[.,:]\d)")   # A2O is OCR for A20
HEADER = re.compile(r"(Kapitel( \d+)?|Teil [A-D] \| .+|Begegnungen A\d\+?|\d{1,3})")
PICTURE_KEEP = 330   # picture text up to this length is kept (often a short caption or proverb)
PICTURE = re.compile(r"<!-- Start of picture text -->.*?<!-- End of picture text -->", re.S)
CHAPTER = re.compile(r"Kapitel\W{0,12}?(\d{1,2})\b")
INSTR = re.compile(r"^(Ergänzen|Ordnen|Schreiben|Hören|Lesen|Bilden|Kreuzen|Beantworten|"
                   r"Sprechen|Spielen|Verbinden|Setzen|Formen|Antworten|Suchen|Wählen|Markieren|"
                   r"Sammeln|Berichten|Notieren|Vergleichen|Üben|Ergänze|Finden|Kombinieren)\b")


def rebuild_table(page, bbox, gap=7.0, ytol=3.0):
    """Rows of a table from the PDF's own word positions (the Markdown table splits words)."""
    import pymupdf
    words = page.get_text("words", clip=pymupdf.Rect(*bbox))
    words.sort(key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows, cur, cy = [], [], None
    for w in words:
        y = (w[1] + w[3]) / 2
        if cy is None or abs(y - cy) <= ytol:
            cur.append(w)
            cy = y if cy is None else (cy + y) / 2
        else:
            rows.append(cur)
            cur, cy = [w], y
    if cur:
        rows.append(cur)
    lines = []
    for row in rows:
        row.sort(key=lambda w: w[0])
        out, last = row[0][4], row[0][2]
        for w in row[1:]:
            out += (" | " if w[0] - last > gap else " ") + w[4]
            last = w[2]
        lines.append(out)
    return "\n".join(lines)


def clean_page(r, page):
    """Markdown of one page with headers/footers dropped and tables rebuilt from word positions."""
    text = r["text"]
    edits = []
    for b in r.get("page_boxes") or []:
        a, z = b["pos"]
        if b["class"] in ("page-header", "page-footer"):
            edits.append((a, z, ""))
        elif b["class"] == "table":
            edits.append((a, z, "\n\n" + rebuild_table(page, b["bbox"]) + "\n\n"))
    for a, z, new in sorted(edits, reverse=True):
        text = text[:a] + new + text[z:]
    return text


def strip_markup(line):
    """One line of Markdown -> plain text."""
    line = re.sub(r"</?(mark|sup|sub|b|i)>", "", line)
    line = re.sub(r"<br\s*/?>", " ", line)
    line = line.replace("**", "").replace("`", "")
    line = re.sub(r"(?<![\w_])_(?=\S)(.+?)(?<=\S)_(?![\w_])", r"\1", line)
    return re.sub(r"[ \t]+", " ", line).strip()


def table_line(line):
    """'| a | b |' -> 'a | b'; separator rows vanish."""
    cells = [strip_markup(c) for c in line.strip().strip("|").split("|")]
    if all(re.fullmatch(r"[-: ]*", c) for c in cells):
        return None
    cells = [c for c in cells if c]
    return " | ".join(cells) if cells else None


def page_to_units(md):
    """Markdown of one page -> list of dicts {text, heading, label, table}."""
    units, cur = [], None
    md = PICTURE.sub(lambda m: m.group(0)[len("<!-- Start of picture text -->"):-len("<!-- End of picture text -->")]
                     if len(m.group(0)) < PICTURE_KEEP else "", md)   # long picture text = map noise
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)

    def flush():
        nonlocal cur
        if cur and cur["lines"]:
            cur["text"] = "\n".join(cur["lines"]).strip()
            if cur["text"]:
                units.append(cur)
        cur = None

    def start(**kw):
        nonlocal cur
        flush()
        cur = {"lines": [], "heading": False, "label": "", "table": False, **kw}

    start()
    for raw in md.splitlines():
        is_head = bool(re.match(r"\s*#{1,6}\s", raw))
        is_table = raw.lstrip().startswith("|")
        if is_table:
            line = table_line(raw)
            if line is None:
                continue
            cur["table"] = True
        else:
            line = strip_markup(re.sub(r"^\s*#{1,6}\s*", "", raw))
        if line and HEADER.fullmatch(line):     # running page header, not content
            continue
        if not line:
            if cur["lines"] and not cur["lines"][-1] == "":
                cur["lines"].append("")
            continue
        m = LABEL.match(line)
        only_label = len(" ".join(cur["lines"]).strip()) < 8 and cur["label"]
        if (is_head and not only_label) or (m and not is_table):
            start(heading=is_head, label=m.group(1).replace("O", "0") if m else "")
        cur["lines"].append(line)
    flush()
    return units


def split_big(text, size=PACK):
    parts, cur = [], ""
    paras = []
    for para in re.split(r"\n\s*\n|\n", text):
        para = para.strip()
        if len(para) > size:                       # one very long line: cut at sentence ends
            paras += [s for s in re.split(r"(?<=[.!?:])\s+", para) if s]
        elif para:
            paras.append(para)
    for para in paras:
        if cur and len(cur) + len(para) + 1 > size:
            parts.append(cur)
            cur = para
        else:
            cur = f"{cur}\n{para}" if cur else para
    if cur:
        parts.append(cur)
    return parts


def units_to_chunks(units):
    """Join short sections, split long ones. Returns list of dicts {text, labels, heading, table}."""
    chunks, cur = [], None
    for u in units:
        pieces = split_big(u["text"]) if len(u["text"]) > MAX_CHUNK else [u["text"]]
        for k, piece in enumerate(pieces):
            item = {"text": piece, "labels": [u["label"]] if u["label"] and k == 0 else [],
                    "heading": u["heading"] and k == 0, "table": u["table"]}
            if cur and len(cur["text"]) < MIN_SEC and len(cur["text"]) + len(piece) + 2 <= MAX_CHUNK:
                cur["text"] += "\n\n" + piece
                cur["labels"] += item["labels"]
                cur["heading"] |= item["heading"]
                cur["table"] |= item["table"]
            else:
                if cur:
                    chunks.append(cur)
                cur = item
    if cur:
        chunks.append(cur)
    return chunks


def ctype_of(ch):
    if ch["labels"] or any(INSTR.match(p.strip()) for p in ch["text"][:400].split("\n")):
        return "exercise"
    return "explanation" if ch["heading"] or ch["table"] else "text"


def letter_ratio(s):
    return sum(c.isalpha() for c in s) / max(1, len(s))


def solution_pages(stem):
    """Page numbers the old pipeline tagged as answer key."""
    f = OLD / f"{stem}.jsonl"
    if not f.exists():
        return set()
    out = set()
    for line in open(f, encoding="utf-8"):
        r = json.loads(line)
        if r.get("kind") == "solution":
            out.add(r["page"])
    return out


def level_of(pdf):
    parts = pdf.parts
    return parts[-2].upper() if "books" in parts else "ALL"


def main():
    import pymupdf4llm
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=0)
    a = ap.parse_args()

    pdf = Path(a.pdf)
    import pymupdf
    doc = pymupdf.open(str(pdf))
    n_pages = len(doc)
    last = a.last or n_pages
    skip = solution_pages(pdf.stem)
    pages = [p for p in range(a.first, last + 1) if p not in skip]
    print(f"{pdf.name}: reading pages {a.first}-{last} ({len(pages)} pages; this book has {len(skip)} answer-key pages, never read here)")

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{pdf.stem}_chunks.jsonl"
    level, chapter, recs, dropped = level_of(pdf), "", [], 0
    for i in range(0, len(pages), 20):
        batch = pages[i:i + 20]
        res = pymupdf4llm.to_markdown(str(pdf), pages=[p - 1 for p in batch], page_chunks=True,
                                      use_ocr=False, show_progress=False)
        for p, r in zip(batch, res):
            m = CHAPTER.search(r["text"])
            if m:
                chapter = m.group(1)
            for n, ch in enumerate(units_to_chunks(page_to_units(clean_page(r, doc[p - 1])))):
                if len(ch["text"]) < MIN_CHARS or letter_ratio(ch["text"]) < 0.5:
                    dropped += 1
                    continue
                recs.append({"chunk_id": f"{pdf.stem}_p{p:04d}_{n}", "book": pdf.stem, "level": level,
                             "kind": "book" if "books" in pdf.parts else "extra", "page": p, "chapter": chapter, "labels": ch["labels"],
                             "ctype": ctype_of(ch), "text": ch["text"]})
        print(f"  pages up to {batch[-1]} done, {len(recs)} chunks so far", flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    L = [len(r["text"]) for r in recs]
    c = Counter(r["ctype"] for r in recs)
    print(f"\nwrote {out_path}")
    print(f"{len(recs)} chunks (dropped {dropped} tiny or junk), median {int(statistics.median(L))} chars, "
          f"max {max(L)}, under 200 chars: {sum(x < 200 for x in L)}")
    print(f"types: {dict(c)};  chunks with exercise labels: {sum(bool(r['labels']) for r in recs)};  "
          f"with chapter: {sum(bool(r['chapter']) for r in recs)}")


if __name__ == "__main__":
    main()
