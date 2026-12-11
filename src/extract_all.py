"""Run the structure-based extractor on every PDF that has a real text layer, one after another.

    python src/extract_all.py            # A1 book, Wikibooks, all Goethe files (about 20-30 min)
    python src/extract_all.py --skip-done   # leave out PDFs that already have an output file

Scanned books (B1, B2, Heilmann) are not in this list: they need an OCR path first.
The A2 book is already done.
"""
import subprocess
import sys
from pathlib import Path

TEXT_LAYER = [
    "data/raw/books/A1/begegnungen_a1_kursarbeitsbuch.pdf",
    "data/raw/extra/wikibooks_grammatik_hauptseite.pdf",
] + sorted(str(p) for p in Path("data/raw/extra").glob("goethe_*.pdf"))

if __name__ == "__main__":
    skip_done = "--skip-done" in sys.argv
    for pdf in TEXT_LAYER:
        out = Path("data/processed_v2") / f"{Path(pdf).stem}_chunks.jsonl"
        if skip_done and out.exists():
            print(f"skip {pdf} (already done)")
            continue
        print(f"\n=== {pdf}", flush=True)
        r = subprocess.run([sys.executable, "src/extract_clean.py", pdf])
        if r.returncode:
            print(f"FAILED: {pdf} (continuing with the next one)")
