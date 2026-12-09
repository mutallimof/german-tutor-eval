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

from embed_index import COLLECTION, INDEX_DIR, embed, get_collection

CFG = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
ORDER = ["A1", "A2", "B1", "B2", "C1", "C2"]


def levels_up_to(level):
    return ORDER[: ORDER.index(level.upper()) + 1] + ["ALL"]


def retrieve(query, k=None, level=None, path=INDEX_DIR, embed_fn=embed):
    k = k or int(CFG["top_k"])
    col = get_collection(path)
    where = {"level": {"$in": levels_up_to(level)}} if level else None
    res = col.query(query_embeddings=embed_fn([query]), n_results=k, where=where)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({"text": doc, "book": meta["book"], "level": meta["level"],
                     "kind": meta["kind"], "page": meta["page"],
                     "score": round(1 - dist, 4)})      # cosine similarity, higher is better
    return hits


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--level", default=None)
    ap.add_argument("-k", type=int, default=None)
    a = ap.parse_args()
    for i, h in enumerate(retrieve(a.query, k=a.k, level=a.level), 1):
        snippet = h["text"][:220].replace("\n", " ")
        print(f"{i}. [{h['level']}] {h['book']} p.{h['page']}  score {h['score']}\n   {snippet}\n")
