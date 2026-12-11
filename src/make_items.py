"""Merge the private A2 and B1 item drafts and assign a dev/test split (30 dev, rest test).

    python src/make_items.py
Reads  data/private_eval/items_draft.jsonl and items_b1_draft.jsonl  (private, git-ignored)
Writes data/private_eval/items.jsonl
The split is stratified by level and topic and uses a fixed seed (42), so it never changes between runs.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

SEED, N_DEV = 42, 30
REQUIRED = ("id", "level", "type", "question", "answer", "topic", "source_page", "explain_pages")


def check(items):
    ids = set()
    for it in items:
        miss = [k for k in REQUIRED if k not in it]
        assert not miss, f"{it.get('id')} misses {miss}"
        assert it["id"] not in ids, f"duplicate id {it['id']}"
        ids.add(it["id"])
        assert "___" in it["question"] or "___" not in it["answer"], it["id"]


def assign_split(items, n_dev=N_DEV, seed=SEED):
    """Each (level, topic) group gives about 30% of its items to dev; largest remainders fill up to n_dev."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for it in items:
        groups[(it["level"], it["topic"])].append(it)
    share, rest = {}, []
    for key, g in sorted(groups.items()):
        exact = len(g) * n_dev / len(items)
        share[key] = int(exact)
        rest.append((exact - int(exact), key))
    short = n_dev - sum(share.values())
    for _, key in sorted(rest, reverse=True)[:short]:
        share[key] += 1
    for key, g in sorted(groups.items()):
        g = sorted(g, key=lambda x: x["id"])
        rng.shuffle(g)
        for i, it in enumerate(g):
            it["split"] = "dev" if i < share[key] else "test"
    return items


if __name__ == "__main__":
    d = Path("data/private_eval")
    items = []
    for f in ("items_draft.jsonl", "items_b1_draft.jsonl"):
        items += [json.loads(l) for l in open(d / f, encoding="utf-8") if l.strip()]
    check(items)
    assign_split(items)
    with open(d / "items.jsonl", "w", encoding="utf-8") as f:
        for it in sorted(items, key=lambda x: x["id"]):
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    for lvl in ("A2", "B1"):
        sub = [i for i in items if i["level"] == lvl]
        print(lvl, len(sub), "items:", sum(i["split"] == "dev" for i in sub), "dev,", sum(i["split"] == "test" for i in sub), "test")
    print("total", len(items), "->", sum(i["split"] == "dev" for i in items), "dev /", sum(i["split"] == "test" for i in items), "test")
    topics = defaultdict(lambda: [0, 0])
    for i in items:
        topics[i["topic"]][i["split"] == "test"] += 1
    print("topics with no dev item:", [t for t, (a, b) in topics.items() if a == 0])
    print("topics with no test item:", [t for t, (a, b) in topics.items() if b == 0])
