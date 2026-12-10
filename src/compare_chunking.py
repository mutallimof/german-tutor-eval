"""Compare old chunks and new structure-based chunks on the A2 book only.

Run from the project root, with Ollama running:
    python src/compare_chunking.py --embed --rebuild   # embeds the new A2 chunks from scratch (about 15 min)
    python src/compare_chunking.py            # runs 12 questions on old and new, prints top hits
    python src/compare_chunking.py --lookup A25 --chapter 6   # find an exercise by its label

New chunks go to index_v2/ (the real index/ is never touched).
A keyword pass is only a rough signal: read the printed snippets and judge by eye.
"""
import argparse
import json
import math
import re
from collections import Counter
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


def embed_new(rebuild=False):
    if rebuild:
        try:
            chromadb.PersistentClient(path=NEW_DIR).delete_collection("german")
        except Exception:
            pass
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


STOP = set("wie was wer wo wann und oder man ist sind die der das ein eine mit im in den dem es zu auf für von bei nach als wird werden".split())


def stems(text):
    out = []
    for w in re.findall(r"[a-zäöüß]+", text.lower()):
        if w in STOP or len(w) < 3:
            continue
        out.append(w[:5])
    return out


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.tf = [Counter(stems(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(docs)
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def top(self, q, k=30):
        qs = stems(q)
        sc = []
        for i, t in enumerate(self.tf):
            s = 0.0
            for w in qs:
                f = t.get(w, 0)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            sc.append((s, i))
        return [i for s, i in sorted(sc, reverse=True)[:k] if s > 0]


def hybrid(rows, bm, col, q, vec, k=5, pool=30):
    """Reciprocal rank fusion of embedding hits and BM25 hits."""
    ids = [r["chunk_id"] for r in rows]
    dense = col.query(query_embeddings=vec, n_results=pool)["ids"][0]
    sparse = [ids[i] for i in bm.top(q, pool)]
    score = {}
    for lst in (dense, sparse):
        for rank, cid in enumerate(lst):
            score[cid] = score.get(cid, 0) + 1 / (60 + rank)
    order = sorted(score, key=score.get, reverse=True)
    by_id = {r["chunk_id"]: r for r in rows}
    return [(by_id[c]["text"], {"page": by_id[c]["page"], "ctype": by_id[c]["ctype"],
                                "labels": ",".join(by_id[c]["labels"])}) for c in order]


def soft_pref(hits, k=5):
    """Keep the normal top k; only if it holds no explanation, swap the last hit for the best one."""
    top = hits[:k]
    if all(m["ctype"] == "exercise" for _, m in top):
        best = next((h for h in hits[k:k + 10] if h[1]["ctype"] != "exercise"), None)
        if best:
            top = top[:-1] + [best]
    return top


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
    rows = load_new()
    bm = BM25([r["text"] for r in rows])
    names = ["old", "new", "hybrid", "hybrid+soft"]
    ok = dict.fromkeys(names, 0)
    expl = dict.fromkeys(names, 0)
    for q, kw in QUESTIONS:
        vec = embed([q])
        print(f"\n{q}   (keyword: {kw})")
        hy = hybrid(rows, bm, new, q, vec)
        sets = {"old": query(old, vec, {"book": BOOK}), "new": query(new, vec),
                "hybrid": hy[:5], "hybrid+soft": soft_pref(hy)}
        for n in names:
            ok[n] += show(n, sets[n], kw)
            expl[n] += sum(m.get("ctype", "exercise") != "exercise" for _, m in sets[n])
    n = len(QUESTIONS)
    print("\nkeyword pass   " + "   ".join(f"{k} {ok[k]}/{n}" for k in names))
    print("top-5 not exercises   " + "   ".join(f"{k} {expl[k]}/{5 * n}" for k in names))


TARGETS = {  # question index -> pages that explain it (checked by hand in the book)
    0: {214, 208}, 1: {28}, 2: {157, 88}, 3: {143}, 4: {205, 157}, 5: {267, 181},
    6: {186, 176}, 7: {62}, 8: {261}, 9: {185, 169}, 10: {54, 262}, 11: {30},
}


def rank_of(hits_pages, targets):
    for i, pg in enumerate(hits_pages, 1):
        if pg in targets:
            return i
    return None


def rank_check():
    new, rows = new_collection(), load_new()
    bm = BM25([r["text"] for r in rows])
    res = {"dense": [], "hybrid": []}
    print("rank of the first correct page (- = not in top 30)")
    for i, (q, _) in enumerate(QUESTIONS):
        vec = embed([q])
        d = new.query(query_embeddings=vec, n_results=30)["metadatas"][0]
        rd = rank_of([m["page"] for m in d], TARGETS[i])
        rh = rank_of([m["page"] for _, m in hybrid(rows, bm, new, q, vec)[:30]], TARGETS[i])
        res["dense"].append(rd)
        res["hybrid"].append(rh)
        print(f"  dense {rd or '-':>2}  hybrid {rh or '-':>2}   {q}")
    for k, v in res.items():
        hit = lambda n: sum(1 for r in v if r and r <= n)
        mrr = sum(1 / r for r in v if r) / len(v)
        print(f"{k}: hit@1 {hit(1)}/12  hit@3 {hit(3)}/12  hit@5 {hit(5)}/12  hit@10 {hit(10)}/12  MRR {mrr:.2f}")


def lookup(label, chapter):
    hits = [r for r in load_new() if label.upper() in r["labels"] and (not chapter or r["chapter"] == chapter)]
    print(f"{len(hits)} chunk(s) with label {label}" + (f" in chapter {chapter}" if chapter else ""))
    for r in hits:
        print(f"\n--- p.{r['page']} chapter {r['chapter']} labels {r['labels']} ---\n{r['text']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="with --embed: start the new index from scratch")
    ap.add_argument("--rank", action="store_true")
    ap.add_argument("--lookup")
    ap.add_argument("--chapter", default="")
    a = ap.parse_args()
    if a.embed:
        embed_new(a.rebuild)
    elif a.rank:
        rank_check()
    elif a.lookup:
        lookup(a.lookup, a.chapter)
    else:
        compare()
