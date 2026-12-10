"""Compare old chunks and new structure-based chunks on the A2 book only.

Run from the project root, with Ollama running:
    python src/compare_chunking.py --embed    # one time: embeds the new A2 chunks (about 15 min)
    python src/compare_chunking.py            # runs 12 questions on old and new, prints top hits
    python src/compare_chunking.py --lookup A25 --chapter 6   # find an exercise by its label

New chunks go to index_v2/ (the real index/ is never touched).
A keyword pass is only a rough signal: read the printed snippets and judge by eye.
"""
import argparse
import json
from pathlib import Path

import chromadb

from embed_index import embed
from retrieve import INDEX_DIR

BOOK = "begegnungen_a2_kursarbeitsbuch"
NEW = Path(f"data/processed_v2/{BOOK}_chunks.jsonl")
NEW_DIR = "index_v2"

QUESTIONS = [
    ("Wie benutzt man Wechselpräpositionen?", "Wechsel"),
    ("Wann benutzt man sein und wann haben im Perfekt?", "Perfekt"),
    ("Wo steht das Verb im Nebensatz mit weil?", "weil"),
    ("Wie dekliniert man Adjektive?", "Deklination"),
    ("Was bedeutet obwohl und wie benutzt man es?", "obwohl"),
    ("Wie bildet man den Komparativ und Superlativ?", "Komparativ"),
    ("Wie funktioniert ein Relativsatz?", "Relativ"),
    ("Wann benutzt man nicht und wann kein?", "kein"),
    ("Was sind trennbare Verben?", "trennbar"),
    ("Wie gibt man Empfehlungen mit sollten?", "sollte"),
    ("Wie benutzt man Modalverben?", "Modalverb"),
    ("Was sind reflexive Verben?", "reflexiv"),
]


def new_collection():
    return chromadb.PersistentClient(path=NEW_DIR).get_or_create_collection(
        "german", metadata={"hnsw:space": "cosine"})


def load_new():
    return [json.loads(l) for l in open(NEW, encoding="utf-8") if l.strip()]


def embed_new():
    col, rows = new_collection(), load_new()
    have = set(col.get(ids=[r["chunk_id"] for r in rows])["ids"])
    todo = [r for r in rows if r["chunk_id"] not in have]
    print(f"{len(have)} already embedded, {len(todo)} to go")
    for i in range(0, len(todo), 16):
        part = todo[i:i + 16]
        col.add(ids=[r["chunk_id"] for r in part], documents=[r["text"] for r in part],
                embeddings=embed([r["text"] for r in part]),
                metadatas=[{"book": r["book"], "level": r["level"], "kind": r["kind"],
                            "page": r["page"], "chapter": r["chapter"], "ctype": r["ctype"],
                            "labels": ",".join(r["labels"])} for r in part])
        print(f"  {min(i + 16, len(todo))}/{len(todo)}", flush=True)


def query(col, vec, where=None, k=5):
    res = col.query(query_embeddings=vec, n_results=k, where=where)
    return list(zip(res["documents"][0], res["metadatas"][0]))


def show(tag, hits, kw):
    ok = any(kw.lower() in d.lower() for d, _ in hits)
    print(f"  {tag}: {'PASS' if ok else 'FAIL'}")
    for i, (d, m) in enumerate(hits[:3], 1):
        extra = f" {m.get('ctype', '')} {m.get('labels', '')}".rstrip()
        print(f"    {i}. p.{m['page']}{extra}  {d[:95].replace(chr(10), ' ')}")
    return ok


def compare():
    old = chromadb.PersistentClient(path=INDEX_DIR).get_collection("german")
    new = new_collection()
    po = pn = expl = 0
    for q, kw in QUESTIONS:
        vec = embed([q])
        print(f"\n{q}   (keyword: {kw})")
        ho = query(old, vec, {"book": BOOK})
        hn = query(new, vec)
        po += show("old", ho, kw)
        pn += show("new", hn, kw)
        expl += sum(m["ctype"] != "exercise" for _, m in hn)
    print(f"\nkeyword pass  old {po}/{len(QUESTIONS)}   new {pn}/{len(QUESTIONS)}")
    print(f"new top-5 hits that are not exercises: {expl}/{5 * len(QUESTIONS)}")


def lookup(label, chapter):
    hits = [r for r in load_new() if label.upper() in r["labels"] and (not chapter or r["chapter"] == chapter)]
    print(f"{len(hits)} chunk(s) with label {label}" + (f" in chapter {chapter}" if chapter else ""))
    for r in hits:
        print(f"\n--- p.{r['page']} chapter {r['chapter']} labels {r['labels']} ---\n{r['text']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--lookup")
    ap.add_argument("--chapter", default="")
    a = ap.parse_args()
    if a.embed:
        embed_new()
    elif a.lookup:
        lookup(a.lookup, a.chapter)
    else:
        compare()
