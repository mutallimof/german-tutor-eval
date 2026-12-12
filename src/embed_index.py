"""Embed all chunks with bge-m3 (via Ollama) and store them in a ChromaDB index.

Run from the project root, with Ollama running:
    python src/embed_index.py            # adds only chunks that are not in the index yet
    python src/embed_index.py --rebuild  # delete the index and start again
    python src/embed_index.py --limit 50 # quick test on 50 chunks

Reads   data/processed/chunks.jsonl      (answer-key chunks are never in this file)
Writes  index/                           (private, git-ignored)
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import yaml

CFG = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
INDEX_DIR = os.environ.get("GT_INDEX", "index")   # GT_INDEX=index_open selects the public (open books only) index
COLLECTION = "german"
BATCH = 16


def embed(texts):
    """Return one embedding per text, using the model named in the config."""
    import ollama
    return ollama.embed(model=CFG["embed_model"], input=texts)["embeddings"]


def get_collection(path=INDEX_DIR):
    import chromadb
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def build_index(chunks_file="data/processed/chunks.jsonl", path=INDEX_DIR,
                embed_fn=embed, limit=0, batch=BATCH, show_progress=True):
    col = get_collection(path)
    rows = [json.loads(l) for l in open(chunks_file, encoding="utf-8")]
    if limit:
        rows = rows[:limit]
    have = set(col.get(include=[])["ids"])
    todo = [r for r in rows if r["chunk_id"] not in have]
    print(f"{len(rows)} chunks in file, {len(have)} already indexed, {len(todo)} to do")
    it = range(0, len(todo), batch)
    if show_progress:
        from tqdm import tqdm
        it = tqdm(it, unit="batch")
    for i in it:
        part = todo[i:i + batch]
        col.add(ids=[r["chunk_id"] for r in part],
                documents=[r["text"] for r in part],
                embeddings=embed_fn([r["text"] for r in part]),
                metadatas=[{"book": r["book"], "level": r["level"],
                            "kind": r["kind"], "page": r["page"]} for r in part])
    print(f"index now holds {col.count()} chunks")
    return col


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--legacy", action="store_true", help="old fixed-size chunks (replaced by the structure-based index)")
    a = ap.parse_args()
    if not a.legacy:
        raise SystemExit("The index is now built from data/processed_v2 with: python src/compare_chunking.py --embed\n"
                         "This old script would mix the old fixed-size chunks into it. Use --legacy only on purpose.")
    if a.rebuild and Path(INDEX_DIR).exists():
        shutil.rmtree(INDEX_DIR)
    build_index(limit=a.limit)
