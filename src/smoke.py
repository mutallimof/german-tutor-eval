"""Smoke test: 5 questions through all three conditions, end to end, with a real model.

Run from the project root, with Ollama running and the index built:
    python src/smoke.py --model gemma3:4b --level A2

C0 = model alone, C1 = + textbook retrieval, C2 = + learner memory.
For C2 two facts are stored for a throw-away learner called "smoke" and removed again at the end,
so your own memory is not touched. About 15 answers: expect 15 to 30 minutes on a CPU.
Writes logs/smoke_<date>.csv (private). Exit code 1 if any answer failed.
"""
import argparse
import csv
import sys
from datetime import date
from pathlib import Path

import memory as M
import tutor

QUESTIONS = ["Wann benutzt man den Dativ?",
             "Wie bildet man das Perfekt mit sein?",
             "Wo steht das Verb in einem Nebensatz mit weil?",
             'Was heißt "Feierabend" auf Englisch?',
             "Erkläre den Komparativ."]
SEED_FACTS = [{"type": "mistake", "text": "Verwechselt Dativ und Akkusativ nach in"},
              {"type": "goal", "text": "Bereitet sich auf die B1 Prüfung vor"}]
LEARNER = "smoke"


def problems(turn):
    """What is wrong with an answer, if anything."""
    a = turn["answer"]
    found = []
    if len(a.strip()) < 10:
        found.append("empty or very short")
    if "<think>" in a or "</think>" in a:
        found.append("thinking text left in answer")
    if turn["rag"] and not turn["sources"]:
        found.append("retrieval returned nothing")
    return found


def run_smoke(model, level, questions=QUESTIONS, ask_fn=tutor.ask, memory_path=M.MEMORY_DIR,
              embed_fn=M.embed, log_path=None, echo=print):
    rows = []
    M.add_facts(SEED_FACTS, LEARNER, memory_path, embed_fn)
    try:
        for q in questions:
            for cond in ("C0", "C1", "C2"):
                mem = ""
                if cond == "C2":
                    mem = M.format_memory(M.recall(q, learner=LEARNER, path=memory_path, embed_fn=embed_fn))
                try:
                    t = ask_fn(q, model, level, use_rag=(cond != "C0"), memory_text=mem)
                    err = "; ".join(problems(t))
                    row = {"question": q, "condition": cond, "seconds": t["seconds"], "sources": len(t["sources"]),
                           "memory_used": bool(mem), "problems": err, "answer": t["answer"]}
                except Exception as e:
                    row = {"question": q, "condition": cond, "seconds": 0, "sources": 0,
                           "memory_used": bool(mem), "problems": f"{type(e).__name__}: {e}", "answer": ""}
                if cond == "C2" and not row["problems"] and not mem:
                    row["problems"] = "memory was not recalled"
                rows.append(row)
                echo(f"{cond} {row['seconds']:>6}s  src={row['sources']} mem={int(row['memory_used'])}  "
                     f"{'OK' if not row['problems'] else 'PROBLEM: ' + row['problems']}  | {q}")
    finally:
        M.forget("all", LEARNER, memory_path)
    if log_path:
        Path(log_path).parent.mkdir(exist_ok=True)
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=tutor.CFG["chat_models"][0])
    ap.add_argument("--level", default="A2")
    a = ap.parse_args()
    rows = run_smoke(a.model, a.level, log_path=f"logs/smoke_{date.today()}.csv")
    bad = [r for r in rows if r["problems"]]
    print(f"\n{len(rows) - len(bad)}/{len(rows)} answers OK. Details: logs/smoke_{date.today()}.csv")
    sys.exit(1 if bad else 0)
