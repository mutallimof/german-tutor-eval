"""Extract, chunk and index the OPEN books (public track): Deutsch im Blick and German 101.

Run from the project root, with Ollama running (needs: pip install pymupdf, already in the venv):
    python src/open_books.py extract            # PDFs in Deutsch!/open -> data/processed_open/<book>_chunks.jsonl
    python src/open_books.py index              # embeds them into index_open/ (bge-m3, resumable)
    python src/open_books.py stats              # chunk counts and a few samples

The chunk records have the same fields as the private index (chunk_id, book, level, kind, page, chapter, labels,
ctype), so retrieve.py works unchanged:  set GT_INDEX=index_open  (PowerShell: $env:GT_INDEX="index_open").
Chunks never cross a page. Page = PDF page number. Open books only: no data from the Begegnungen books ends up here.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

OPEN_DIR = Path(r"C:\Users\fikre\Desktop\Deutsch!\open")
OUT = Path("data/processed_open")
INDEX = "index_open"
BOOKS = {  # file stem -> (book id, level, licence)
    "DeutschImBlick-textbook": ("deutsch_im_blick", "A2", "CC BY 4.0"),
    "German-101-1770130518": ("german_101", "A1", "CC BY"),
}
MAX_CHUNK = 1400
MIN_CHARS = 80
CHAPTER = re.compile(r"^\s*(Kapitel \d+|Section \d+-\d+[^\n]{0,60})\s*$", re.M)
EXERCISE = re.compile(r"(_{3,}|\bErgänzen\b|\bSchreiben Sie\b|\bFill in\b|\bAnswer the\b|\bBeantworten\b|"
                      r"\bMatch\b|\bAktivität\b|\bÜbung\b|^\s*\d+\.\s+\S.*\?\s*$)", re.M)
NOISE = re.compile(r"^(\d+ \| .*|.* \| \d+|https?://\S+|You can view them online.*|One or more interactive.*)$", re.M)


def page_texts(pdf):
    """List of page texts: PyMuPDF if available, else pdftotext (page break = form feed)."""
    try:
        import pymupdf
        with pymupdf.open(str(pdf)) as doc:
            return [p.get_text("text") for p in doc]
    except ImportError:
        out = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
        return out.split("\f")[:-1]


def clean(t):
    t = t.replace("\u00ad", "")
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)
    t = NOISE.sub("", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def split_page(text):
    """Paragraphs (blank-line separated, or runs of lines) packed up to MAX_CHUNK; long ones cut at line ends."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units = []
    for p in paras:
        if len(p) <= MAX_CHUNK:
            units.append(p)
        else:
            cur = ""
            for line in p.split("\n"):
                if cur and len(cur) + len(line) + 1 > MAX_CHUNK:
                    units.append(cur)
                    cur = line
                else:
                    cur = f"{cur}\n{line}" if cur else line
            if cur:
                units.append(cur)
    chunks, cur = [], ""
    for u in units:
        if cur and len(cur) + len(u) + 2 > MAX_CHUNK:
            chunks.append(cur)
            cur = u
        else:
            cur = f"{cur}\n\n{u}" if cur else u
    if cur:
        chunks.append(cur)
    return chunks


def ctype_of(text):
    hits = len(EXERCISE.findall(text))
    return "exercise" if hits >= 2 or "___" in text else "explanation"


def letter_ratio(s):
    return sum(c.isalpha() for c in s) / max(1, len(s))


def extract_book(pdf, book, level):
    chapter, rows = "", []
    for pno, raw in enumerate(page_texts(pdf), 1):
        m = CHAPTER.findall(raw)
        if m:
            chapter = m[-1].strip()
        text = clean(raw)
        for n, c in enumerate(split_page(text)):
            if len(c) < MIN_CHARS or letter_ratio(c) < 0.5:
                continue
            rows.append({"chunk_id": f"{book}_p{pno:04d}_{n}", "book": book, "level": level, "kind": "book",
                         "page": pno, "chapter": chapter, "labels": [], "ctype": ctype_of(c), "text": c})
    return rows


def cmd_extract(src):
    OUT.mkdir(parents=True, exist_ok=True)
    for stem, (book, level, _lic) in BOOKS.items():
        pdf = Path(src) / f"{stem}.pdf"
        if not pdf.exists():
            print(f"missing {pdf}")
            continue
        rows = extract_book(pdf, book, level)
        with open(OUT / f"{book}_chunks.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{book}: {len(rows)} chunks ({sum(r['ctype'] == 'exercise' for r in rows)} exercise)")
    # Wikibooks grammar (CC BY-SA 4.0) was already extracted for the private index: reuse it for the open one.
    wb = Path("data/processed_v2/wikibooks_grammatik_hauptseite_chunks.jsonl")
    if wb.exists():
        (OUT / wb.name).write_bytes(wb.read_bytes())
        print(f"wikibooks_grammatik_hauptseite: {sum(1 for _ in open(wb, encoding='utf-8'))} chunks copied")


def cmd_index():
    from embed_index import embed
    import chromadb
    col = chromadb.PersistentClient(path=INDEX).get_or_create_collection("german", metadata={"hnsw:space": "cosine"})
    rows = []
    for f in sorted(OUT.glob("*_chunks.jsonl")):
        rows += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    have = set(col.get(include=[])["ids"])
    todo = [r for r in rows if r["chunk_id"] not in have]
    print(f"{len(rows)} chunks, {len(have)} already embedded, {len(todo)} to go")
    for i in range(0, len(todo), 16):
        part = todo[i:i + 16]
        col.add(ids=[r["chunk_id"] for r in part], documents=[r["text"] for r in part],
                embeddings=embed([r["text"] for r in part]),
                metadatas=[{"book": r["book"], "level": r["level"], "kind": r["kind"], "page": r["page"],
                            "chapter": r["chapter"], "ctype": r["ctype"], "labels": ""} for r in part])
        print(f"  {min(i + 16, len(todo))}/{len(todo)}", flush=True)
    print(f"{INDEX} now holds {col.count()} chunks")


def cmd_stats():
    for f in sorted(OUT.glob("*_chunks.jsonl")):
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        print(f"{f.name}: {len(rows)} chunks, mean {sum(len(r['text']) for r in rows) // max(1, len(rows))} chars, "
              f"{len({r['chapter'] for r in rows})} chapters")
        for r in rows[len(rows) // 2: len(rows) // 2 + 2]:
            print("  ", r["page"], r["ctype"], r["chapter"], "|", r["text"][:140].replace("\n", " "))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "index", "stats"])
    ap.add_argument("--src", default=str(OPEN_DIR))
    a = ap.parse_args()
    {"extract": lambda: cmd_extract(a.src), "index": cmd_index, "stats": cmd_stats}[a.cmd]()
