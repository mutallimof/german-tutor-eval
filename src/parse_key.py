"""Parse the A2 answer key into {chapter: {label: text}} (private; written to data/private_eval/, git-ignored).

    python src/parse_key.py
Key pages carry the chapter number on a line of its own near the top; each entry starts with a label like C10.
"""
import json
import re
from collections import defaultdict

BOOK = "begegnungen_a2_kursarbeitsbuch"
LABEL = re.compile(r"(?m)^\s*([A-D]\d{1,2}(?:\s*,\s*[A-D]\d{1,2})*)\s+(?=\S)")


def parse():
    rows = [json.loads(l) for l in open(f"data/processed/{BOOK}.jsonl", encoding="utf-8")]
    key = defaultdict(dict)
    chapter = None
    for r in rows:
        if r["kind"] != "solution" or r["page"] < 268:
            continue
        text = r["text"]
        head = "\n".join(text.splitlines()[:10])            # page header: page number, chapter number, title
        nums = [int(x) for x in re.findall(r"(?m)^\s*(\d{1,3})\s*$", head) if 1 <= int(x) <= 8]
        if nums:
            chapter = str(nums[0])
        body = text.split("Lösungen", 1)[-1]
        marks = list(LABEL.finditer(body))
        for i, m in enumerate(marks):
            end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
            for lab in re.split(r"\s*,\s*", m.group(1)):
                key[chapter][lab] = {"page": r["page"], "text": re.sub(r"\s+", " ", body[m.end():end]).strip()}
    return key


if __name__ == "__main__":
    key = parse()
    json.dump(key, open("data/private_eval/key_a2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for ch in sorted(key, key=lambda x: int(x) if x else 0):
        print(ch, len(key[ch]), "entries")


def match_to_exercises():
    """Pair every key entry with the exercise chunk it belongs to (same label, most shared words)."""
    key = parse()
    chunks = [json.loads(l) for l in open("data/processed_v2/begegnungen_a2_kursarbeitsbuch_chunks.jsonl", encoding="utf-8")]
    words = lambda t: set(re.findall(r"[a-zäöüß]{4,}", t.lower()))
    out = []
    for hdr_ch, labs in key.items():
        for lab, e in labs.items():
            cands = [c for c in chunks if lab in c["labels"] and c["ctype"] == "exercise"]
            if not cands:
                continue
            kw = words(e["text"])
            best = max(cands, key=lambda c: (len(kw & words(c["text"])) / (len(kw) or 1)
                                             + (0.15 if c["chapter"] == hdr_ch else 0)))
            ov = len(kw & words(best["text"])) / (len(kw) or 1)
            out.append({"label": lab, "key_page": e["page"], "key_chapter": hdr_ch, "chapter": best["chapter"],
                        "page": best["page"], "overlap": round(ov, 2), "key": e["text"], "exercise": best["text"]})
    return out
