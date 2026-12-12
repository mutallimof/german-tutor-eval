"""Judge for learner-question answers: how well does the answer cover the key points of the rule?

    python src/lq_judge.py --conds C0,C1,C2 --model gemma3:4b --judge qwen3:4b
    python src/lq_judge.py --agreement data/private_eval/lq_judge_labels.json --judge qwen3:4b

Score per answer (0-2): 2 = correct and covers the key points; 1 = partly correct or incomplete, or correct but
cluttered by unrelated material; 0 = wrong, invented, unrelated, or not an answer to the question.
Use a judge that is not the graded model, and validate it against hand labels (--agreement) first.
Output: data/eval_runs/lqjudge_<judge>.jsonl (private).
"""
import argparse
import json
import re
from pathlib import Path

from judge import agreement, parse_score
from lq_eval import load_questions

RUNS = Path("data/eval_runs")

PROMPT = """You grade a German tutor's answer to a learner's grammar question (learner level {level}).

Question: {question}
Key points a correct answer should contain:
{points}

Tutor's answer:
\"\"\"
{answer}
\"\"\"

Score 0, 1 or 2:
2 = correct and covers the key points; the examples are right.
1 = partly correct or incomplete, or correct but cluttered with unrelated material or wrong examples.
0 = wrong, invented, unrelated, or does not answer the question.
Reply with one line of JSON only: {{"score": 0, "reason": "max 15 words"}}"""


def build_prompt(q, answer):
    return PROMPT.format(level=q["level"], question=q["question"],
                         points="\n".join(f"- {p}" for p in q["key_points"]), answer=answer[:1800])


def judge_answer(q, answer, judge, chat_fn=None):
    if chat_fn is None:
        import ollama
        chat_fn = ollama.chat
    kwargs = {"model": judge, "messages": [{"role": "user", "content": build_prompt(q, answer)}],
              "options": {"temperature": 0, "seed": 42, "num_predict": 60}}
    if judge.startswith("qwen3"):
        kwargs["think"] = False
    return parse_score(chat_fn(**kwargs)["message"]["content"])


def load_run(cond, model, tag=""):
    p = RUNS / f"lq_{cond}{tag}_{model.replace(':', '-')}.jsonl"
    return {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))} if p.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="C0,C1,C2")
    ap.add_argument("--model", default="gemma3:4b")
    ap.add_argument("--judge", default="qwen3:4b")
    ap.add_argument("--tag", default="", help="run-file tag, e.g. -exlast")
    ap.add_argument("--agreement", default="", help="labels json: list of {cond, id, score}")
    a = ap.parse_args()
    qs = {q["id"]: q for q in load_questions()}
    out = RUNS / f"lqjudge_{a.judge.replace(':', '-')}.jsonl"
    rows = [json.loads(l) for l in open(out, encoding="utf-8")] if out.exists() else []
    done = {(r["cond"], r["model"], r["id"]) for r in rows if not r.get("check")}
    if a.agreement:
        hs, ms = [], []
        with open(out, "a", encoding="utf-8") as f:
            for lab in json.load(open(a.agreement, encoding="utf-8")):
                r = load_run(lab["cond"], a.model, a.tag).get(lab["id"])
                if not r:
                    continue
                s, why = judge_answer(qs[lab["id"]], r["answer"], a.judge)
                if s is not None:
                    hs.append(lab["score"]); ms.append(s)
                f.write(json.dumps({"cond": lab["cond"], "model": a.model, "id": lab["id"], "score": s,
                                    "reason": why, "check": True}, ensure_ascii=False) + "\n")
        print(agreement(hs, ms))
        return
    with open(out, "a", encoding="utf-8") as f:
        for c in a.conds.split(","):
            for iid, r in load_run(c, a.model, a.tag).items():
                if (c, a.model, iid) in done:
                    continue
                s, why = judge_answer(qs[iid], r["answer"], a.judge)
                f.write(json.dumps({"cond": c, "model": a.model, "id": iid, "score": s, "reason": why},
                                   ensure_ascii=False) + "\n")
                f.flush()
    rows = [json.loads(l) for l in open(out, encoding="utf-8")]
    for c in a.conds.split(","):
        sc = [r["score"] for r in rows if r["cond"] == c and r["model"] == a.model and not r.get("check")
              and r["score"] is not None]
        if sc:
            print(f"  {c}: mean {sum(sc) / len(sc):.2f} of 2 (n={len(sc)}; 2s {sc.count(2)}, 1s {sc.count(1)}, 0s {sc.count(0)})")


if __name__ == "__main__":
    main()
