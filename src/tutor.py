"""German tutor: command-line chat with optional textbook retrieval.

Run from the project root, with Ollama running:
    python src/tutor.py --model gemma3:4b --level B1
    python src/tutor.py --model qwen3:4b --level A2 --no-rag      # model alone (condition C0)
    python src/tutor.py --model gemma3:4b --level B1 --memory     # retrieval + memory (C2, Day 6)

In the chat:  /reset forgets the conversation,  /quit leaves.

Prompt order: system prompt, then textbook excerpts, then the learner's message.
Every turn is logged to logs/tutor_<date>.jsonl (private, git-ignored).
"""
import argparse
import json
import re
import time
from datetime import date, datetime
from pathlib import Path

import yaml

CFG = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
MAX_HISTORY = 6          # last 6 messages are kept (3 exchanges)

SYSTEM_PROMPT = """Du bist ein geduldiger Deutschlehrer für Lernende auf dem Niveau {level} (GER).
Antworte nur auf Deutsch, in einfachen Sätzen, die zum Niveau {level} passen.
Erkläre auf Englisch nur dann, wenn der Lernende ausdrücklich darum bittet.
Benutze die Textbuch-Auszüge, wenn sie zur Frage passen, und nenne das Buch und die Seite, zum Beispiel (Begegnungen A2, Seite 45).
Erfinde keine Seitenzahlen. Wenn die Auszüge nicht helfen, sage das kurz und antworte vorsichtig aus deinem Wissen.
Gib am Ende ein kurzes Beispiel und, wenn es passt, eine kleine Übungsfrage.
Korrigiere Fehler des Lernenden freundlich."""


def build_messages(question, level, excerpts, history, memory_text=""):
    """System prompt, then excerpts (and memory), then the learner's message."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT.format(level=level)}]
    messages += history[-MAX_HISTORY:]
    parts = []
    if memory_text:
        parts.append("Was du über den Lernenden weißt:\n" + memory_text)
    if excerpts:
        blocks = [f"[{h['book']}, Seite {h['page']}]\n{h['text']}" for h in excerpts]
        parts.append("Textbuch-Auszüge:\n\n" + "\n\n".join(blocks))
    parts.append("Frage des Lernenden: " + question)
    messages.append({"role": "user", "content": "\n\n".join(parts)})
    return messages


def clean_answer(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def ask(question, model, level, use_rag=True, history=None, memory_text="",
        k=None, chat_fn=None, retrieve_fn=None):
    """One tutor turn. Returns a dict with the answer and everything needed for the log."""
    history = history or []
    excerpts = []
    if use_rag:
        if retrieve_fn is None:
            from retrieve import retrieve as retrieve_fn
        excerpts = retrieve_fn(question, k=k or int(CFG["top_k"]), level=level)
    messages = build_messages(question, level, excerpts, history, memory_text)
    if chat_fn is None:
        import ollama
        chat_fn = ollama.chat
    kwargs = {"model": model, "messages": messages,
              "options": {"temperature": float(CFG["temperature"]) if CFG.get("temperature") is not None else 0,
                          "seed": int(CFG["seed"]), "num_ctx": int(CFG.get("num_ctx", 4096))}}
    if model.startswith("qwen3"):
        kwargs["think"] = False          # qwen3 only; gemma3 has no thinking mode
    t0 = time.time()
    resp = chat_fn(**kwargs)
    answer = clean_answer(resp["message"]["content"])
    return {"question": question, "answer": answer, "model": model, "level": level,
            "rag": use_rag, "memory": bool(memory_text),
            "sources": [{"book": h["book"], "page": h["page"], "score": h["score"]} for h in excerpts],
            "seconds": round(time.time() - t0, 1)}


def log_turn(turn, mode):
    Path("logs").mkdir(exist_ok=True)
    rec = dict(turn, mode=mode, time=datetime.now().isoformat(timespec="seconds"))
    with open(Path("logs") / f"tutor_{date.today()}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=CFG["chat_models"][0])
    ap.add_argument("--level", default="B1", choices=["A1", "A2", "B1", "B2", "C1"])
    ap.add_argument("--no-rag", action="store_true", help="model alone, no textbook retrieval")
    ap.add_argument("--memory", action="store_true", help="add learner memory (needs memory.py, Day 6)")
    a = ap.parse_args()
    if a.memory:
        raise SystemExit("--memory needs src/memory.py, which is written on Day 6.")
    mode = "C0" if a.no_rag else "C1"
    print(f"German tutor | model {a.model} | level {a.level} | mode {mode}. /reset, /quit")
    history = []
    while True:
        try:
            q = input("\nDu: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q == "/quit":
            break
        if q == "/reset":
            history = []
            print("(Gespräch zurückgesetzt)")
            continue
        turn = ask(q, a.model, a.level, use_rag=not a.no_rag, history=history)
        print(f"\nTutor: {turn['answer']}")
        if turn["sources"]:
            print("\n  Quellen: " + "; ".join(f"{s['book']} S.{s['page']}" for s in turn["sources"]))
        print(f"  ({turn['seconds']} s)")
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": turn["answer"]}]
        log_turn(turn, mode)


if __name__ == "__main__":
    main()
