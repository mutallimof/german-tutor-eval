"""Explanation score: a judge model grades the tutor's whole answer (gap word AND explanation) from 0 to 2.

    python src/judge.py --conds C0,C1 --model gemma3:4b --judge qwen3:4b --split dev
    python src/judge.py --agreement data/private_eval/judge_labels.json --judge qwen3:4b

Rubric
  2  the gap word is correct and the explanation is correct and useful for a learner
  1  the gap word is correct but the explanation is wrong, empty or only copies a book sentence,
     or the gap word is incomplete but the explanation is right
  0  the gap word is wrong, or the answer is unrelated, invented or contradicts itself
The judge sees the gold answer. Use a judge that is NOT the model being graded (self-bias), and check it against
hand labels with --agreement before trusting it (quadratic weighted kappa, exact agreement, within one point).
Output: data/eval_runs/judge_<judge>.jsonl  (private).
"""
import argparse
import json
import re
from pathlib import Path

RUNS = Path("data/eval_runs")

PROMPT = """You grade a German tutor's answer to a gap-fill exercise for a learner at level {level}.

Sentence: {question}
Correct word(s): {gold}
Other accepted answers: {alts}

Tutor's answer:
\"\"\"
{answer}
\"\"\"

Score 0, 1 or 2:
2 = the gap word is correct AND the explanation is correct and useful for a learner.
1 = the gap word is correct but the explanation is wrong, empty, or only copies a sentence from a book;
    or the word is incomplete but the explanation is right.
0 = the gap word is wrong, or the answer is unrelated, invented, or contradicts itself.
Reply with one line of JSON only: {{"score": 0, "reason": "max 15 words"}}"""


def build_prompt(item, answer):
    return PROMPT.format(level=item["level"], question=item["question"], gold=item["answer"],
                         alts=", ".join(item.get("alt_answers") or []) or "none", answer=answer[:1500])


def parse_score(text):
    """(score, reason) from the judge's reply; (None, text) if no valid score was found."""
    m = re.search(r'"score"\s*:\s*([012])', text or "")
    if not m:
        m = re.search(r"\b([012])\b", text or "")
    reason = re.search(r'"reason"\s*:\s*"([^"]*)"', text or "")
    return (int(m.group(1)) if m else None), (reason.group(1) if reason else (text or "")[:80])


def judge_answer(item, answer, judge, chat_fn=None):
    if chat_fn is None:
        import ollama
        chat_fn = ollama.chat
    kwargs = {"model": judge, "messages": [{"role": "user", "content": build_prompt(item, answer)}],
              "options": {"temperature": 0, "seed": 42, "num_predict": 60}}
    if judge.startswith("qwen3"):
        kwargs["think"] = False
    return parse_score(chat_fn(**kwargs)["message"]["content"])


def quadratic_kappa(a, b, k=3):
    """Quadratic weighted kappa between two lists of scores 0..k-1."""
    n = len(a)
    if n == 0:
        return float("nan")
    obs = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[x][y] += 1
    ra = [sum(r) for r in obs]
    rb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * obs[i][j]
            den += w * ra[i] * rb[j] / n
    return 1.0 if den == 0 else 1 - num / den


def agreement(human, model):
    n = len(human)
    return {"n": n, "exact": sum(h == m for h, m in zip(human, model)) / n,
            "within_1": sum(abs(h - m) <= 1 for h, m in zip(human, model)) / n,
            "kappa": quadratic_kappa(human, model)}


def load_run(cond, model, tag=""):
    p = RUNS / f"{cond}{tag}_{model.replace(':', '-')}.jsonl"
    return {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))} if p.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="C0,C1,C1T,C2")
    ap.add_argument("--model", default="gemma3:4b")
    ap.add_argument("--judge", default="qwen3:4b")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--agreement", default="", help="labels json (list of {cond, id, score}) to compare the judge with")
    a = ap.parse_args()
    items = {i["id"]: i for i in map(json.loads, open("data/private_eval/items.jsonl", encoding="utf-8"))}
    out = RUNS / f"judge_{a.judge.replace(':', '-')}.jsonl"
    done = {(r["cond"], r["model"], r["id"]) for r in map(json.loads, open(out, encoding="utf-8"))} if out.exists() else set()
    if a.agreement:
        labels = json.load(open(a.agreement, encoding="utf-8"))
        hs, ms = [], []
        with open(out, "a", encoding="utf-8") as f:
            for lab in labels:
                run = load_run(lab["cond"].split("-")[0], a.model, "-" + lab["cond"].split("-")[1] if "-" in lab["cond"] else "")
                r = run.get(lab["id"])
                if not r:
                    continue
                s, why = judge_answer(items[lab["id"]], r["answer"], a.judge)
                if s is not None:
                    hs.append(lab["score"]); ms.append(s)
                f.write(json.dumps({"cond": lab["cond"], "model": a.model, "id": lab["id"], "score": s, "reason": why,
                                    "check": True}, ensure_ascii=False) + "\n")
        print(agreement(hs, ms))
        return
    with open(out, "a", encoding="utf-8") as f:
        for c in a.conds.split(","):
            run = load_run(c, a.model)
            for iid, r in run.items():
                it = items[iid]
                if (a.split != "all" and it["split"] != a.split) or (c, a.model, iid) in done:
                    continue
                s, why = judge_answer(it, r["answer"], a.judge)
                f.write(json.dumps({"cond": c, "model": a.model, "id": iid, "score": s, "reason": why},
                                   ensure_ascii=False) + "\n")
                f.flush()
    rows = [json.loads(l) for l in open(out, encoding="utf-8") if not json.loads(l).get("check")]
    for c in a.conds.split(","):
        sc = [r["score"] for r in rows if r["cond"] == c and r["model"] == a.model and r["score"] is not None]
        if sc:
            print(f"  {c}: mean explanation score {sum(sc) / len(sc):.2f} of 2  (n={len(sc)}; 2s: {sc.count(2)}, 1s: {sc.count(1)}, 0s: {sc.count(0)})")


if __name__ == "__main__":
    main()
