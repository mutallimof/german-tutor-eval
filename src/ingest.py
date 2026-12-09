"""Turn the PDFs in data/raw into page-level JSONL files in data/processed.

Run from the project root:
    python src/ingest.py              # process everything new
    python src/ingest.py --redo       # redo everything
    python src/ingest.py --limit 5    # only the first 5 pages of each PDF (quick test)

Rules:
- A page with a real text layer is read directly.
- A page with no text (scan) is OCR'd with Tesseract (German).
- If a file's text layer has almost no umlauts, it is treated as broken and the
  whole file is OCR'd instead.
- Pages of the answer appendix are tagged kind="solution".
- Folder decides level and kind:  books/<LEVEL>/x.pdf, solutions/<LEVEL>/x.pdf, extra/x.pdf
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

try:
    import pymupdf
except ImportError:  # older PyMuPDF
    import fitz as pymupdf

RAW = Path("data/raw")
OUT = Path("data/processed")
CACHE = OUT / "ocr_cache"
OCR_DPI = 200
OCR_WORKERS = 3          # 8 GB laptop: keep this low
MIN_CHARS = 30           # fewer characters than this means "scan, no text"
UMLAUT_RE = re.compile(r"[äöüÄÖÜß]")


def find_tesseract():
    exe = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
    if exe:
        return exe
    for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
              r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
        if os.path.exists(p):
            return p
    return None


TESS = find_tesseract()


def level_from_name(name):
    m = re.search(r"(?<![a-z0-9])(a1|a2|b1|b2|c1|c2)(?![a-z0-9])", name.lower().replace("_", " "))
    return m.group(1).upper() if m else "ALL"


def classify(pdf):
    """Return (kind, level) from the folder the PDF sits in."""
    parts = pdf.relative_to(RAW).parts
    kind = {"books": "book", "solutions": "solution", "extra": "extra"}.get(parts[0], "extra")
    level = parts[1].upper() if len(parts) > 2 else level_from_name(pdf.stem)
    return kind, level


def text_layer_is_broken(doc, sample=25):
    """True if the PDF has text but almost no umlauts (typical bad OCR layer)."""
    n = len(doc)
    idx = [i for i in range(0, n, max(1, n // sample))][:sample]
    text = " ".join(doc[i].get_text() for i in idx)
    if len(text) < 3000:
        return False
    return len(UMLAUT_RE.findall(text)) / len(text) < 0.004   # German normally ~1.5 %


def ocr_page(args):
    pdf_path, page_no, cache_file = args
    cache_file = Path(cache_file)
    if cache_file.exists():
        return page_no, cache_file.read_text(encoding="utf-8")
    doc = pymupdf.open(pdf_path)
    pix = doc[page_no].get_pixmap(dpi=OCR_DPI, colorspace=pymupdf.csGRAY)
    with tempfile.TemporaryDirectory() as tmp:
        png = os.path.join(tmp, "p.png")
        pix.save(png)
        res = subprocess.run([TESS, png, "stdout", "-l", "deu", "--psm", "3"],
                             capture_output=True, text=True, encoding="utf-8")
    text = res.stdout
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(text, encoding="utf-8")
    return page_no, text


def is_solution_page(text, book_kind):
    head = text[:300]
    return book_kind == "solution" or ("Lösungen" in head and "Anhang" in head)


def process(pdf, limit, redo):
    out = OUT / f"{pdf.stem}.jsonl"
    if out.exists() and not redo:
        print(f"skip   {pdf.name} (already done, use --redo)")
        return
    kind, level = classify(pdf)
    doc = pymupdf.open(pdf)
    n = len(doc) if not limit else min(limit, len(doc))
    broken = text_layer_is_broken(doc)
    texts, need_ocr = {}, []
    for i in range(n):
        t = "" if broken else doc[i].get_text()
        if broken or len(t.strip()) < MIN_CHARS:
            need_ocr.append(i)
        else:
            texts[i] = t
    mode = "OCR all pages (bad text layer)" if broken else f"text layer, {len(need_ocr)} pages need OCR"
    print(f"read   {pdf.name}: {n} pages, level {level}, kind {kind}, {mode}")
    if need_ocr:
        if not TESS:
            sys.exit("Tesseract not found. Install it first (see the guide), or set TESSERACT_CMD.")
        jobs = [(str(pdf), i, str(CACHE / pdf.stem / f"{i + 1:04d}.txt")) for i in need_ocr]
        with Pool(OCR_WORKERS) as pool:
            for k, (i, t) in enumerate(pool.imap_unordered(ocr_page, jobs), 1):
                texts[i] = t
                if k % 20 == 0 or k == len(jobs):
                    print(f"  OCR {k}/{len(jobs)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    kept = 0
    with open(out, "w", encoding="utf-8") as f:
        for i in range(n):
            t = texts.get(i, "").strip()
            if not t:
                continue
            page_kind = "solution" if is_solution_page(t, kind) else kind
            rec = {"book": pdf.stem, "level": level, "kind": page_kind, "page": i + 1, "text": t}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
    chars = sum(len(t) for t in texts.values())
    uml = len(UMLAUT_RE.findall(" ".join(texts.values())))
    print(f"wrote  {out}  ({kept} pages, {chars} chars, {uml} umlauts)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    pdfs = sorted(RAW.rglob("*.pdf"))
    if not pdfs:
        sys.exit("No PDFs found in data/raw. Copy them in first.")
    for pdf in pdfs:
        process(pdf, a.limit, a.redo)


if __name__ == "__main__":
    main()
