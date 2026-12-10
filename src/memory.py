"""Learner memory: short facts about the learner, kept between sessions.

After a session the model writes at most 5 short facts (mistakes, goals, preferences) as JSON.
They are checked, deduplicated and stored in a second ChromaDB collection called "memory".
When the learner asks something, the 3 most similar facts are added to the prompt.

Command line (from the project root, Ollama running):
    python src/memory.py --show                 # list what is stored
    python src/memory.py --forget 2             # delete fact number 2 from the list
    python src/memory.py --forget all           # delete everything for this learner
In the tutor:  python src/tutor.py --memory     (then /memory, /forget N, /forget all)

The store lives in data/learner/memory (private, git-ignored), apart from the textbook index,
so rebuilding the index never touches it.
"""
import argparse
import hashlib
import json
from datetime import datetime

import yaml

CFG = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
MEMORY_DIR = "data/learner/memory"
COLLECTION = "memory"
TYPES = ("mistake", "goal", "preference")
MAX_FACTS = 5            # facts taken from one session
MIN_CHARS, MAX_CHARS = 8, 160
RECALL_CHARS = 700       # about 200 tokens of memory text in the prompt

EXTRACT_SYSTEM = """Du liest, was ein Lernender in einem Gespräch mit einem Deutschlehrer geschrieben hat.
Schreibe höchstens 5 kurze Fakten über den LERNENDEN auf, die später beim Lernen helfen.
Arten: mistake (ein Fehler oder eine Schwäche, die der Lernende selbst gezeigt hat),
goal (ein Lernziel des Lernenden) und preference (eine Vorliebe des Lernenden beim Lernen).
Nur Fakten, die der Lernende selbst gezeigt oder gesagt hat. Keine allgemeinen Grammatikregeln.
Erfinde nichts: schreibe eine Vorliebe nur auf, wenn der Lernende sie in diesem Gespräch ausdrücklich nennt.
Alltagsereignisse (was der Lernende gestern gemacht hat) sind keine Fakten.
Falsche Sätze des Lernenden gehören unter mistake: nenne das grammatische Thema.
Jeder Fakt ist ein kurzer Satz auf Deutsch mit höchstens 15 Wörtern.
Gibt es nichts Passendes, gib eine leere Liste zurück."""

SCHEMA = {"type": "object",
          "properties": {"facts": {"type": "array", "items": {
              "type": "object",
              "properties": {"type": {"type": "string", "enum": list(TYPES)}, "text": {"type": "string"}},
              "required": ["type", "text"]}}},
          "required": ["facts"]}


def embed(texts):
    import ollama
    return ollama.embed(model=CFG["embed_model"], input=texts)["embeddings"]


def get_store(path=MEMORY_DIR):
    import chromadb
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def now():
    return datetime.now().isoformat(timespec="seconds")


# ---------- extract ----------
def transcript(history, max_messages=12, max_chars=400):
    """Only what the learner wrote. Tutor answers are left out: they repeat the notes and cause a feedback loop."""
    mine = [m for m in history if m["role"] == "user"][-max_messages:]
    return "\n".join(f"Lernender: {m['content'][:max_chars]}" for m in mine)


def validate_facts(raw):
    """Keep only well-formed facts: right type, sensible length, no repeats, at most MAX_FACTS."""
    facts, seen = [], set()
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        kind, text = item.get("type"), item.get("text")
        if kind not in TYPES or not isinstance(text, str):
            continue
        text = " ".join(text.split())
        if not (MIN_CHARS <= len(text) <= MAX_CHARS) or text.lower() in seen:
            continue
        seen.add(text.lower())
        facts.append({"type": kind, "text": text})
    return facts[:MAX_FACTS]


def extract_facts(history, model, chat_fn=None):
    """Ask the model for facts about the learner. Returns a validated list (empty if the output is bad)."""
    if not history:
        return []
    if chat_fn is None:
        import ollama
        chat_fn = ollama.chat
    kwargs = {"model": model,
              "messages": [{"role": "system", "content": EXTRACT_SYSTEM},
                           {"role": "user", "content": transcript(history)}],
              "format": SCHEMA,
              "options": {"temperature": 0, "seed": int(CFG["seed"]), "num_predict": 300}}
    if model.startswith("qwen3"):
        kwargs["think"] = False
    try:
        data = json.loads(chat_fn(**kwargs)["message"]["content"])
        return validate_facts(data.get("facts"))
    except Exception:
        return []


# ---------- store ----------
def add_facts(facts, learner="default", path=MEMORY_DIR, embed_fn=embed, threshold=None):
    """Store facts. A fact more than `threshold` similar to a stored one raises its count instead.
    Returns a list of ("new" | "merged", text)."""
    threshold = float(threshold if threshold is not None else CFG.get("memory_dedupe", 0.9))
    col = get_store(path)
    out = []
    for f in facts:
        vec = embed_fn([f["text"]])[0]
        merged = False
        if col.get(where={"learner": learner}, include=[])["ids"]:
            res = col.query(query_embeddings=[vec], n_results=1, where={"learner": learner})
            if res["ids"][0] and 1 - res["distances"][0][0] >= threshold:
                fid, meta = res["ids"][0][0], res["metadatas"][0][0]
                col.update(ids=[fid], metadatas=[dict(meta, count=int(meta["count"]) + 1, last_seen=now())])
                out.append(("merged", res["documents"][0][0]))
                merged = True
        if not merged:
            fid = hashlib.sha1(f"{learner}|{now()}|{f['text']}".encode()).hexdigest()[:16]
            col.add(ids=[fid], documents=[f["text"]], embeddings=[vec],
                    metadatas=[{"learner": learner, "type": f["type"], "count": 1,
                                "created": now(), "last_seen": now()}])
            out.append(("new", f["text"]))
    return out


def list_facts(learner="default", path=MEMORY_DIR):
    """All facts of a learner, most often seen first. The position in this list is the number for /forget."""
    res = get_store(path).get(where={"learner": learner})
    rows = [{"id": i, "text": d, **m} for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]
    return sorted(rows, key=lambda r: (-int(r["count"]), r["created"]))


def recall(query, k=None, learner="default", path=MEMORY_DIR, embed_fn=embed):
    """The k stored facts most similar to the query (default 3), trimmed to about 200 tokens."""
    k = k or int(CFG.get("memory_k", 3))
    col = get_store(path)
    n = len(col.get(where={"learner": learner}, include=[])["ids"])
    if n == 0:
        return []
    res = col.query(query_embeddings=embed_fn([query]), n_results=min(k, n), where={"learner": learner})
    facts, used = [], 0
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        if used + len(doc) > RECALL_CHARS:
            break
        used += len(doc)
        facts.append({"text": doc, "type": meta["type"], "count": int(meta["count"]),
                      "score": round(1 - dist, 4)})
    return facts


def format_memory(facts):
    """Text for the prompt: one line per fact."""
    return "\n".join(f"- {f['text']}" for f in facts)


def forget(which, learner="default", path=MEMORY_DIR):
    """which = 'all' or a 1-based position from list_facts(). Returns how many facts were deleted."""
    col = get_store(path)
    rows = list_facts(learner, path)
    if str(which).lower() == "all":
        ids = [r["id"] for r in rows]
    else:
        i = int(which)
        ids = [rows[i - 1]["id"]] if 1 <= i <= len(rows) else []
    if ids:
        col.delete(ids=ids)
    return len(ids)


def end_session(history, model, learner="default", path=MEMORY_DIR, embed_fn=embed, chat_fn=None):
    """Extract facts from the finished chat and store them. Returns [("new"|"merged", text), ...]."""
    return add_facts(extract_facts(history, model, chat_fn), learner, path, embed_fn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", default="default")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--forget", help="a number from --show, or 'all'")
    ap.add_argument("--sim", nargs=2, metavar=("TEXT1", "TEXT2"), help="print the bge-m3 similarity of two texts")
    a = ap.parse_args()
    if a.sim:
        import numpy as np
        u, v = (np.array(x) for x in embed(list(a.sim)))
        print(f"similarity {float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v))):.3f}  (dedupe threshold is "
              f"{CFG.get('memory_dedupe', 0.9)})")
        raise SystemExit
    if a.forget:
        print(f"deleted {forget(a.forget, a.learner)} fact(s)")
    rows = list_facts(a.learner)
    if a.show or a.forget:
        print(f"{len(rows)} fact(s) for learner '{a.learner}'")
        for n, r in enumerate(rows, 1):
            print(f"{n:>2}. [{r['type']}] {r['text']}  (x{r['count']}, last seen {r['last_seen']})")
