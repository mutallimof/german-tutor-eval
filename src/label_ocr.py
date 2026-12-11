"""Recover the circled exercise labels (C2, A25 ...) that the full-page OCR loses in the B1 book.

    python src/label_ocr.py <pdf> [out.json] [first last]   # writes {page: [labels top to bottom]}
The labels sit in a fixed strip of the left margin as circles; we find the circles, then OCR only their insides.
"""
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pymupdf

DPI = 200
LAB = re.compile(r"^[A-D]\d{1,2}$")


def circles(page, x0=40, x1=115):
    pix = page.get_pixmap(dpi=DPI, clip=pymupdf.Rect(x0, 0, x1, page.rect.height), colorspace=pymupdf.csGRAY)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    th = cv2.dilate((img < 150).astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        x, y, w, h = cv2.boundingRect(c)
        if 40 <= w <= 100 and 40 <= h <= 100 and 0.75 <= w / h <= 1.35:
            out.append((y, img[y:y + h, x:x + w]))
    return [c for _, c in sorted(out, key=lambda t: t[0])]


def read_label(crop, tmp):
    h, w = crop.shape
    votes = Counter()
    for margin in (0.12, 0.17, 0.22):
        m = int(margin * w)
        for scale in (4, 5):
            big = cv2.resize(crop[m:h - m, m:w - m], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            _, bw = cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            bw = cv2.copyMakeBorder(bw, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
            cv2.imwrite(tmp, bw)
            o = subprocess.run(["tesseract", tmp, "-", "--psm", "7", "-c", "tessedit_char_whitelist=ABCD0123456789"],
                               capture_output=True, text=True).stdout.strip()
            if LAB.match(o):
                votes[o] += 1 + (len(o) - 2) * 0.1      # a longer label wins a tie (digits are often dropped)
    return votes.most_common(1)[0][0] if votes else ""


def main(pdf, out, first=1, last=0):
    doc = pymupdf.open(pdf)
    tmp = tempfile.mktemp(suffix=".png")
    res = {int(k): v for k, v in json.load(open(out, encoding="utf-8")).items()} if Path(out).exists() else {}
    for i, page in enumerate(doc, 1):
        if i < first or (last and i > last):
            continue
        labs = [read_label(c, tmp) for c in circles(page)]
        if labs:
            res[i] = labs
        if i % 30 == 0:
            print(f"  page {i}/{len(doc)}", flush=True)
    json.dump(res, open(out, "w", encoding="utf-8"), indent=0)
    n = sum(len(v) for v in res.values())
    bad = sum(1 for v in res.values() for x in v if not x)
    print(f"{n} circles on {len(res)} pages, {bad} unreadable -> {out}")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2] if len(a) > 2 else "data/processed_v2/labels_b1.json",
         int(a[3]) if len(a) > 3 else 1, int(a[4]) if len(a) > 4 else 0)
