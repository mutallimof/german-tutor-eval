"""Summarise learner-question scores: means per condition, paired bootstrap CIs, by level.

    python src/lq_analyze.py data/private_eval/lq_judge_labels.json
    python src/lq_analyze.py data/eval_runs/lqjudge_qwen3-4b.jsonl --model gemma3:4b

Input: a json list or jsonl of {cond, id, score}. Prints only aggregate numbers (safe to publish).
"""
import argparse
import json
import random


def load(path):
    txt = open(path, encoding="utf-8").read().strip()
    rows = json.loads(txt) if txt.startswith("[") else [json.loads(l) for l in txt.splitlines() if l.strip()]
    return [r for r in rows if r.get("score") is not None and not r.get("check")]


def table(rows):
    t = {}
    for r in rows:
        t.setdefault(r["cond"], {})[r["id"]] = r["score"]
    return t


def mean(xs):
    return sum(xs) / len(xs)


def paired_ci(a, b, n=10000, seed=42):
    """Mean of (b - a) over shared ids with a 95% paired bootstrap CI."""
    ids = sorted(set(a) & set(b))
    d = [b[i] - a[i] for i in ids]
    rng = random.Random(seed)
    boots = sorted(mean([rng.choice(d) for _ in d]) for _ in range(n))
    return mean(d), boots[int(0.025 * n)], boots[int(0.975 * n)], len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--model", default="")
    a = ap.parse_args()
    rows = [r for r in load(a.path) if not a.model or r.get("model", a.model) == a.model]
    t = table(rows)
    for c in sorted(t):
        v = list(t[c].values())
        print(f"{c}: mean {mean(v):.2f}/2  n={len(v)}  (2s {v.count(2)}, 1s {v.count(1)}, 0s {v.count(0)}; share 2 = {v.count(2)/len(v):.0%}, share 0 = {v.count(0)/len(v):.0%})")
    for x, y in [("C0", "C1"), ("C0", "C2"), ("C1", "C2")]:
        if x in t and y in t:
            m, lo, hi, n = paired_ci(t[x], t[y])
            print(f"{y} - {x}: {m:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}, n={n})")
    qs = {json.loads(l)["id"]: json.loads(l)["level"] for l in open("eval/learner_questions_public.jsonl", encoding="utf-8")}
    for lv in ("A2", "B1"):
        print(lv + ": " + ", ".join(f"{c} {mean([s for i, s in t[c].items() if qs[i] == lv]):.2f}" for c in sorted(t)))


if __name__ == "__main__":
    main()
