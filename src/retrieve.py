"""Find the chunks that best answer a question.

    from retrieve import retrieve
    hits = retrieve("Wann benutzt man den Dativ?", k=5, level="B1")

Command line:
    python src/retrieve.py "Wann benutzt man den Dativ?" --level B1 -k 5

level="B1" returns chunks of B1 and all lower levels, plus chunks tagged ALL
(for example grammar books). level=None searches everything.
"""
import argparse

import yaml

from bm25 import BM25, fuse
from embed_index import COLLECTION, INDEX_DIR, embed, get_collection

CFG = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
ORDER = ["A1", "A2", "B1", "B2", "C1", "C2"]


def levels_up_to(level):
    return ORDER[: ORDER.index(level.upper()) + 1] + ["ALL"]


_BM25 = {}


def _keyword_index(col, path, where):
    """BM25 over the chunks that pass the level filter; built once per index and level."""
    key = (path, col.count(), str(where))
    if key not in _BM25:
        got = col.get(where=where, include=["documents", "metadatas"])
        _BM25[key] = (got["ids"], got["documents"], got["metadatas"], BM25(got["documents"]))
    return _BM25[key]


def apply_policy(hits, k, exercises="keep"):
    """exercises: "keep" = as ranked, "last" = explanation chunks first, "drop" = leave exercise chunks out."""
    if exercises == "drop":
        hits = [h for h in hits if h["ctype"] != "exercise"]
    elif exercises == "last":
        hits = [h for h in hits if h["ctype"] != "exercise"] + [h for h in hits if h["ctype"] == "exercise"]
    return hits[:k]


def retrieve(query, k=None, level=None, path=INDEX_DIR, embed_fn=embed, mode=None, exercises=None):
    """mode "hybrid" (default) fuses embedding hits with BM25 keyword hits; "dense" uses embeddings only.
    exercises: see apply_policy (needs the ctype field of the structure-based index)."""
    k = k or int(CFG["top_k"])
    mode = mode or CFG.get("retrieval", "hybrid")
    exercises = exercises or CFG.get("exercises", "keep")   # keep | last (explanations first) | drop
    pool = k if exercises == "keep" else max(k, 30)
    col = get_collection(path)
    where = {"level": {"$in": levels_up_to(level)}} if level else None
    vec = embed_fn([query])
    if mode == "hybrid":
        ids, docs, metas, bm = _keyword_index(col, path, where)
        dense = col.query(query_embeddings=vec, n_results=30, where=where)
        sparse = [ids[i] for i in bm.top(query, 30)]
        pos = {cid: i for i, cid in enumerate(ids)}
        hits = []
        for cid, sc in fuse(dense["ids"][0], sparse)[:pool]:
            i = pos[cid]
            m = metas[i]
            hits.append({"text": docs[i], "book": m["book"], "level": m["level"], "kind": m["kind"],
                         "page": m["page"], "ctype": m.get("ctype", ""),
                         "score": round(sc, 4)})   # fused rank score, not a similarity
        return apply_policy(hits, k, exercises)
    res = col.query(query_embeddings=vec, n_results=pool, where=where)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({"text": doc, "book": meta["book"], "level": meta["level"],
                     "kind": meta["kind"], "page": meta["page"], "ctype": meta.get("ctype", ""),
                     "score": round(1 - dist, 4)})      # cosine similarity, higher is better
    return apply_policy(hits, k, exercises)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--level", default=None)
    ap.add_argument("-k", type=int, default=None)
    a = ap.parse_args()
    for i, h in enumerate(retrieve(a.query, k=a.k, level=a.level), 1):
        snippet = h["text"][:220].replace("\n", " ")
        print(f"{i}. [{h['level']}] {h['book']} p.{h['page']}  score {h['score']}\n   {snippet}\n")
