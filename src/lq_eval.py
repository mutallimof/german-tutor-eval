"""Learner-question track: does the textbook (and memory) make the tutor's answer to a rule question better?

    python src/lq_eval.py --conds C0,C1,C2 --model gemma3:4b --limit 3     # smoke test, 3 questions
    python src/lq_eval.py --conds C0,C1,C2 --model gemma3:4b               # all 42 questions

Conditions: C0 model alone, C1 + textbook retrieval, C2 + retrieval + learner memory.
Memory: each question gets the three stored facts of a simulated learner of the same level
(eval/memory_learners.json, round robin), written as the memory prompt text. Memory facts are fixed, so C2 tests
"does a memory block help or distract" and not memory retrieval (that is tested separately).
Resumable: finished ids are skipped. Output data/eval_runs/lq_<cond>_<model>.jsonl (private: answers + excerpts).
"""
import argparse
import json
from pathlib import Path

import tutor

Q = Path("eval/learner_questions_public.jsonl")
LEARNERS = Path("eval/memory_learners.json")
RUNS = Path("data/eval_runs")


def load_questions(path=Q):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def memory_for(question_index, level, learners):
    """Facts of a simulated learner at the same level, chosen round robin by question position."""
    pool = [l for l in learners if l["level"] == level] or learners
    chosen = pool[question_index % len(pool)]
    return chosen["id"], "\n".join(f"- {f['text']}" for f in chosen["facts"])


def run_one(q, idx, cond, model, learners, chat_fn=None, retrieve_fn=None):
    mem_id, mem_text = ("", "")
    if cond == "C2":
        mem_id, mem_text = memory_for(idx, q["level"], learners)
    turn = tutor.ask(q["question"], model, q["level"], use_rag=cond != "C0", memory_text=mem_text,
                     chat_fn=chat_fn, retrieve_fn=retrieve_fn)
    return {"id": q["id"], "cond": cond, "model": model, "level": q["level"], "question": q["question"],
            "answer": turn["answer"], "sources": turn["sources"], "excerpts": turn["excerpts"],
            "memory_learner": mem_id, "seconds": turn["seconds"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conds", default="C0,C1,C2")
    ap.add_argument("--model", default="gemma3:4b")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prompt", default="v1", choices=["v1", "v2"])
    ap.add_argument("--exercises", default="", choices=["", "keep", "last", "drop"],
                    help="retrieval policy: last = explanation chunks first, drop = no exercise chunks")
    a = ap.parse_args()
    tutor.CFG["rag_prompt"] = a.prompt
    if a.exercises:
        import retrieve
        retrieve.CFG["exercises"] = a.exercises
    qs = load_questions()
    learners = json.load(open(LEARNERS, encoding="utf-8"))["learners"]
    if a.limit:
        qs = qs[: a.limit]
    RUNS.mkdir(parents=True, exist_ok=True)
    tag = ("" if a.prompt == "v1" else "-v2") + (f"-ex{a.exercises}" if a.exercises else "")
    for cond in a.conds.split(","):
        out = RUNS / f"lq_{cond}{tag}_{a.model.replace(':', '-')}.jsonl"
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set()
        with open(out, "a", encoding="utf-8") as f:
            for i, q in enumerate(qs):
                if q["id"] in done:
                    continue
                rec = run_one(q, i, cond, a.model, learners)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{cond} {q['id']} {rec['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
