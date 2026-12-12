"""Evaluation runner: conditions C0 (model alone), C1 (retrieval), C2 (retrieval + learner memory).
C1R = C1 with query rewriting (the model names the grammar topic first; realistic). C2R = C1R + memory.
Diagnostic only: C1T = C1 with the topic name added to the retrieval query (an oracle: shows the ceiling of retrieval).

Run from the project root, Ollama running:
    python src/evaluate.py --retrieval-only --split dev          # no chat model: hit@k / MRR, dense vs hybrid
    python src/evaluate.py --split dev --conds C0,C1,C2 --model gemma3:4b
    python src/evaluate.py --split dev --conds C0,C1 --limit 5   # quick check
    python src/evaluate.py --summary --split dev                 # only print the tables from saved runs

Items:  data/private_eval/items.jsonl (private).  Raw answers go to data/eval_runs/ (private).
Only the aggregate tables are meant to be published.

How an item is asked: the tutor gets the gap sentence with the instruction to give the missing word(s) in the
first line. Retrieval (C1, C2) searches with the gap sentence only. Scoring looks at the first line only.
C2 uses a separate memory store (data/learner/memory_eval) filled with the facts of a simulated learner.
"""
import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ITEMS = Path("data/private_eval/items.jsonl")
RUNS = Path("data/eval_runs")
MEM_EVAL = "data/learner/memory_eval"
BOOK_OF = {"A2": "begegnungen_a2_kursarbeitsbuch", "B1": "begegnungen_b1_kursarbeitsbuch"}
LEARNER_OF = {"A2": "L1", "B1": "L2"}      # simulated learner used for C2 at each level
INSTRUCTION = ("Ergänze die Lücke (___). Beginne deine Antwort mit \"Antwort:\" und dem fehlenden Wort oder den "
               "fehlenden Wörtern. Danach eine kurze Erklärung.\n\n")
RUN_TAG = ""             # set by --prompt v2 so the tuning runs do not overwrite the baseline runs
MAX_TOKENS = 200          # enough for an answer plus a short explanation; keeps the laptop runs shorter


# ---------- scoring (pure functions) ----------
def norm(text):
    text = re.sub(r"[\*_`\"'„“”‚‘’.,;:!?()\[\]]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


ANTWORT = re.compile(r"(?im)^\W*antwort\s*\*{0,2}\s*:\s*\*{0,2}\s*(.+)$")     # "Antwort: x", "**Antwort:** x"


def extract_answer(text):
    """The gap filler: the text after "Antwort:" if the model wrote it, otherwise the first line."""
    m = ANTWORT.search(text)
    line = m.group(1).strip() if m else next((l.strip() for l in text.splitlines() if l.strip()), "")
    bold = re.search(r"\*\*(.+?)\*\*", line)
    if bold:
        line = bold.group(1)
    line = re.sub(r"^(antwort|lösung|answer|die antwort( ist)?|das fehlende wort( ist)?)\s*[:\-]?\s*", "", line, flags=re.I)
    return line.strip()


def is_correct(item, answer_text):
    """Exact match of the first line (after cleaning) with the gold answer or an accepted alternative;
    or the first line is the complete sentence with the gold answer filled in."""
    first = extract_answer(answer_text)
    golds = {norm(item["answer"])} | {norm(a) for a in item.get("alt_answers", [])}
    if norm(first) in golds:
        return True
    stem = re.search(r"(\w+)___", item["question"])        # ending gap such as "Patient___": the whole word counts too
    if stem and norm(first) in {norm(stem.group(1)) + g for g in golds}:
        return True
    nf = norm(first)
    for g in golds:                                          # a span of the filled sentence that contains the gold word
        filled = norm(item["question"].replace("___", g))
        if not stem and nf and nf != g and nf in filled and re.search(r"(?<!\w)" + re.escape(g) + r"(?!\w)", nf):
            return True
    m = ANTWORT.search(answer_text)
    first_line = m.group(1).strip() if m else next((l.strip() for l in answer_text.splitlines() if l.strip()), "")
    for g in golds:
        filled = norm(item["question"].replace("___", g))
        if len(filled.split()) >= 3 and filled in norm(first_line):
            return True
    return False


def bootstrap_ci(values, n=10000, seed=42, alpha=0.05):
    """Mean and 95% percentile interval of a list of numbers (0/1 scores or paired differences)."""
    if not values:
        return (float("nan"),) * 3
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(k)) / k for _ in range(n))
    return sum(values) / k, means[int(n * alpha / 2)], means[int(n * (1 - alpha / 2)) - 1]


def hit_metrics(ranks):
    """ranks: first correct rank per item (None = not found)."""
    n = len(ranks)
    out = {f"hit@{k}": sum(1 for r in ranks if r and r <= k) / n for k in (1, 3, 5, 10)}
    out["MRR"] = sum(1 / r for r in ranks if r) / n
    return out


def first_hit_rank(hits, item):
    """Rank (1-based) of the first retrieved chunk from the right book on a page that explains the topic."""
    book, pages = BOOK_OF[item["level"]], set(item.get("explain_pages") or [])
    for i, h in enumerate(hits, 1):
        if h["book"] == book and h["page"] in pages:
            return i
    return None


_REWRITES = {}


def rewrite_cached(item, model):
    """Topic words for an item from the chat model; saved to disk so a re-run never asks twice."""
    path = RUNS / f"rewrites_{model.replace(':', '-')}.json"
    if model not in _REWRITES:
        _REWRITES[model] = json.load(open(path, encoding="utf-8")) if path.exists() else {}
    cache = _REWRITES[model]
    if item["id"] not in cache:
        from query_rewrite import rewrite
        cache[item["id"]] = rewrite(item["question"].replace("___", "…"), model)
        RUNS.mkdir(parents=True, exist_ok=True)
        json.dump(cache, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    return cache[item["id"]]


_ROUTES = {}


def route_cached(item, model):
    """Topic names chosen from the closed list (topic_router.py); saved to disk so a re-run never asks twice."""
    path = RUNS / f"routes{RUN_TAG}_{model.replace(':', '-')}.json"
    if model not in _ROUTES:
        _ROUTES[model] = json.load(open(path, encoding="utf-8")) if path.exists() else {}
    cache = _ROUTES[model]
    if item["id"] not in cache:
        from topic_router import route
        cache[item["id"]] = route(item["question"].replace("___", "…"), model)
        RUNS.mkdir(parents=True, exist_ok=True)
        json.dump(cache, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    return cache[item["id"]]


def query_for(item, style, model=None):
    """Retrieval query. stem = the gap sentence alone (what a learner pastes); both = topic name + stem (ORACLE:
    the topic comes from the item, so it shows what retrieval could give if the query were good)."""
    stem = item["question"].replace("___", "…")
    if style == "rewrite":
        topic = rewrite_cached(item, model)
        return f"{topic}. {stem}" if topic else stem
    if style == "routed_emb":
        from embed_index import embed
        from topic_router import route_embed
        names = route_embed(stem, embed)
        return f"{' '.join(names)}. {stem}"
    if style == "routed":
        names = route_cached(item, model)
        return f"{' '.join(names)}. {stem}" if names else stem
    return {"stem": stem, "topic": item["topic"], "both": f"{item['topic']}. {stem}"}[style]


# ---------- running ----------
def load_items(split):
    rows = [json.loads(l) for l in open(ITEMS, encoding="utf-8") if l.strip()]
    return [r for r in rows if split == "all" or r["split"] == split]


def retrieval_only(items, model=None, styles=None):
    from retrieve import retrieve
    scored = [i for i in items if i.get("explain_pages")]
    print(f"{len(scored)} of {len(items)} items have explanation pages (the rest are left out of hit@k)")
    for style in (styles or ("stem", "rewrite", "routed", "routed_emb", "both", "topic")):
        tag = {"stem": "query = gap sentence", "rewrite": f"query = model's topic words + gap sentence ({model})",
               "routed": f"query = topic chosen from a closed list + gap sentence ({model})",
               "routed_emb": "query = nearest topics by embedding (no chat model) + gap sentence",
               "both": "query = topic + gap sentence (ORACLE)", "topic": "query = topic name only (ORACLE)"}[style]
        print(f"\n{tag}")
        for mode, ex in (("dense", "keep"), ("hybrid", "keep"), ("hybrid", "last")):
            ranks, self_hit = [], 0
            for i in scored:
                hits = retrieve(query_for(i, style, model), k=10, level=i["level"], mode=mode, exercises=ex)
                ranks.append(first_hit_rank(hits, i))
                self_hit += any(h["book"] == BOOK_OF[i["level"]] and h["page"] == i["source_page"] for h in hits[:5])
            m = hit_metrics(ranks)
            print(f"  {mode:7s} exercises={ex:5s} " + "  ".join(f"{k} {v:.2f}" for k, v in m.items())
                  + f"   own exercise in top 5: {self_hit}/{len(scored)}")


def seed_memory():
    """Fill the evaluation memory store with the facts of the simulated learners (once)."""
    import memory as M
    for lrn in json.load(open("eval/memory_learners.json", encoding="utf-8"))["learners"]:
        if not M.list_facts(lrn["id"], MEM_EVAL):
            M.add_facts([{"type": f["type"], "text": f["text"]} for f in lrn["facts"]], lrn["id"], MEM_EVAL)


def run_condition(items, cond, model, limit=0):
    import tutor
    from retrieve import retrieve
    tutor.CFG["max_tokens"] = MAX_TOKENS
    if cond in ("C2", "C2R", "C2G", "C2E"):
        import memory as M
        seed_memory()
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{cond}{RUN_TAG}_{model.replace(':', '-')}.jsonl"
    done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")} if path.exists() else set()
    todo = [i for i in items if i["id"] not in done][: limit or None]
    print(f"{cond} {model}: {len(done)} done, {len(todo)} to run")
    with open(path, "a", encoding="utf-8") as f:
        for n, it in enumerate(todo, 1):
            stem = it["question"]
            mem = ""
            if cond in ("C2", "C2R", "C2G", "C2E"):
                mem = M.format_memory(M.recall(stem, learner=LEARNER_OF[it["level"]], path=MEM_EVAL))
            style = {"C1T": "both", "C1R": "rewrite", "C2R": "rewrite", "C1G": "routed", "C2G": "routed", "C1E": "routed_emb", "C2E": "routed_emb"}.get(cond, "stem")   # C1T = oracle (diagnostic)
            t = tutor.ask(INSTRUCTION + stem, model, it["level"], use_rag=cond != "C0", memory_text=mem,
                          retrieve_fn=lambda q, k, level, it=it, st=style: retrieve(query_for(it, st, model), k=k, level=level))
            rec = {"id": it["id"], "cond": cond, "model": model, "answer": t["answer"], "sources": t["sources"], "excerpts": t.get("excerpts", []),
                   "seconds": t["seconds"], "correct": is_correct(it, t["answer"])}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0:
                print(f"  {n}/{len(todo)}", flush=True)


def rescore(items, conds, model):
    """Recompute 'correct' for saved answers with the current scoring rules (no model calls)."""
    by_id = {i["id"]: i for i in items}
    for c in conds:
        p = RUNS / f"{c}{RUN_TAG}_{model.replace(':', '-')}.jsonl"
        if not p.exists():
            continue
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        changed = 0
        for r in rows:
            if r["id"] in by_id:
                new = is_correct(by_id[r["id"]], r["answer"])
                changed += new != r["correct"]
                r["correct"] = new
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{c}: {changed} scores changed")


def load_run(cond, model):
    p = RUNS / f"{cond}{RUN_TAG}_{model.replace(':', '-')}.jsonl"
    return {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))} if p.exists() else {}


def summary(items, conds, model):
    runs = {c: load_run(c, model) for c in conds}
    print(f"\nModel {model}, split {items[0]['split'] if len({i['split'] for i in items}) == 1 else 'mixed'}")
    for c in conds:
        got = [runs[c][i["id"]]["correct"] for i in items if i["id"] in runs[c]]
        if got:
            m, lo, hi = bootstrap_ci([int(x) for x in got])
            print(f"  {c}: {sum(got)}/{len(got)} correct  {m:.2f}  (95% CI {lo:.2f}-{hi:.2f})")
    for a, b in (("C0", "C1"), ("C0", "C1R"), ("C1", "C1R"), ("C1R", "C2R"), ("C1", "C2"), ("C0", "C2"), ("C1", "C1T"), ("C1", "C1G"), ("C0", "C1G"), ("C1", "C1E"), ("C0", "C1E"), ("C1E", "C1G"), ("C1G", "C2G"), ("C0", "C2G")):
        if a in runs and b in runs:
            d = [int(runs[b][i["id"]]["correct"]) - int(runs[a][i["id"]]["correct"])
                 for i in items if i["id"] in runs[a] and i["id"] in runs[b]]
            if d:
                m, lo, hi = bootstrap_ci(d)
                print(f"  {b} minus {a}: {m:+.2f}  (95% CI {lo:+.2f} to {hi:+.2f}, {len(d)} items)")
    by = defaultdict(lambda: defaultdict(list))
    for i in items:
        for c in conds:
            if i["id"] in runs[c]:
                by[i["level"]][c].append(int(runs[c][i["id"]]["correct"]))
    for lvl, d in sorted(by.items()):
        print(f"  {lvl}: " + "  ".join(f"{c} {sum(v)}/{len(v)}" for c, v in d.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--conds", default="C0,C1,C2")
    ap.add_argument("--model", default="gemma3:4b")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--styles", default="", help="with --retrieval-only: comma list of stem,rewrite,routed,both,topic")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--prompt", default="v1", choices=["v1", "v2"], help="RAG system prompt variant (dev tuning)")
    ap.add_argument("--rescore", action="store_true", help="re-score saved answers with the current rules")
    a = ap.parse_args()
    if a.split == "test":
        print("TEST split: run it once, only after the settings are frozen (Day 10).")
    global RUN_TAG
    if a.prompt != "v1":
        import tutor
        tutor.CFG["rag_prompt"] = a.prompt
        RUN_TAG = "-" + a.prompt
    items = load_items(a.split)
    conds = a.conds.split(",")
    if a.retrieval_only:
        return retrieval_only(items, a.model, a.styles.split(",") if a.styles else None)
    if a.rescore:
        rescore(items, conds, a.model)
        a.summary = True
    if not a.summary:
        t0 = time.time()
        for c in conds:
            run_condition(items, c, a.model, a.limit)
        print(f"done in {time.time() - t0:.0f} s")
    summary(items, conds, a.model)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
