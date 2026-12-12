"""German tutor: command-line chat with optional textbook retrieval.

Run from the project root, with Ollama running:
    python src/tutor.py --model gemma3:4b --level B1
    python src/tutor.py --model qwen3:4b --level A2 --no-rag      # model alone (condition C0)
    python src/tutor.py --model gemma3:4b --level B1 --memory     # retrieval + memory (C2)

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

SYSTEM_BASE = """Du bist ein geduldiger Deutschlehrer für Lernende auf dem Niveau {level} (GER).
Antworte auf Deutsch, in kurzen, einfachen Sätzen, die zum Niveau {level} passen. Höchstens 8 Sätze.
Beginne sofort mit der Antwort. Keine Begrüßung, kein "Okay", keine Vorstellung.
Schreibt der Lernende auf Englisch oder bittet er um eine Erklärung auf Englisch, antworte auf Englisch.
Gib ein kurzes Beispiel und, wenn es passt, eine kleine Übungsfrage.
Korrigiere Fehler des Lernenden freundlich und zeige zuerst den richtigen Satz."""

# The only difference between conditions C0 and C1: what the prompt says about the textbook.
SYSTEM_RAG = """Benutze die Textbuch-Auszüge, wenn sie zur Frage passen. Sie sind Seiten aus Lehrbüchern, nicht die Arbeit des Lernenden.
Kopiere keine Aufgaben aus den Auszügen. Schreibe eine eigene kleine Übungsfrage.
Schreibe keine Seitenzahlen in die Antwort, die Quellen werden automatisch angezeigt.
Wenn die Auszüge die Frage nicht beantworten, sage das in einem Satz und antworte nur, wenn du dir sicher bist. Erfinde nichts."""

# Variant v2 (dev tuning): solve the task first, use excerpts only for a rule, never copy or start exercises.
SYSTEM_RAG_V2 = """Die Textbuch-Auszüge sind Lehrbuchseiten. Sie enthalten oft Übungen mit Lücken, die NICHT zur Frage gehören.
Löse zuerst selbst die Aufgabe des Lernenden. Benutze die Auszüge nur, wenn sie eine Regel oder Erklärung zu genau diesem Thema enthalten.
Übernimm niemals Wörter oder Lösungen aus den Übungen in den Auszügen. Beginne keine neue Übung und schreibe keine neue Übungsfrage.
Schreibe keine Seitenzahlen. Wenn die Auszüge nicht helfen, ignoriere sie. Erfinde nichts."""

SYSTEM_NO_RAG = """Nenne keine Buchtitel und keine Seitenzahlen.
Wenn du etwas nicht sicher weißt, sage das. Erfinde nichts."""


def system_prompt(level, rag=True):
    rag_text = SYSTEM_RAG_V2 if CFG.get("rag_prompt") == "v2" else SYSTEM_RAG
    return SYSTEM_BASE.format(level=level) + "\n" + (rag_text if rag else SYSTEM_NO_RAG)


ENGLISH_HINTS = {"the", "is", "what", "how", "why", "when", "explain", "difference", "between", "in", "english",
                 "does", "mean", "use", "can", "you", "me", "please", "of", "and", "to", "a", "an"}


def is_english(text):
    """True if the question looks English (at least 3 English function words and no umlauts)."""
    words = re.findall(r"[a-zäöüß]+", text.lower())
    return sum(w in ENGLISH_HINTS for w in words) >= 3 and not re.search(r"[äöüß]", text.lower())


def build_messages(question, level, excerpts, history, memory_text="", rag=True):
    """System prompt, then excerpts (and memory), then the learner's message."""
    messages = [{"role": "system", "content": system_prompt(level, rag)}]
    messages += history[-MAX_HISTORY:]
    parts = []
    if memory_text:
        parts.append("Was du über den Lernenden weißt (nur Hinweise; sprich sie nicht an, benutze sie still, wenn sie zur Frage passen; wenn das Textbuch etwas anderes sagt, gilt das Textbuch):\n" + memory_text)
    if excerpts:
        blocks = [f"[{h['book']}, Seite {h['page']}]\n{h['text']}" for h in excerpts]
        parts.append("Textbuch-Auszüge:\n\n" + "\n\n".join(blocks))
    parts.append("Frage des Lernenden: " + question + ("\n(Please answer in English.)" if is_english(question) else ""))
    messages.append({"role": "user", "content": "\n\n".join(parts)})
    return messages


def clean_answer(text):
    """Remove thinking text: a full <think>...</think> block, or everything up to a lone </think>."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def ask(question, model, level, use_rag=True, history=None, memory_text="",
        k=None, chat_fn=None, retrieve_fn=None):
    """One tutor turn. Returns a dict with the answer and everything needed for the log."""
    history = history or []
    excerpts = []
    if use_rag:
        if retrieve_fn is None:
            from retrieve import retrieve as retrieve_fn
        excerpts = retrieve_fn(question, k=k or int(CFG["top_k"]), level=level)
    messages = build_messages(question, level, excerpts, history, memory_text, rag=use_rag)
    if chat_fn is None:
        import ollama
        chat_fn = ollama.chat
    kwargs = {"model": model, "messages": messages,
              "options": {"temperature": float(CFG["temperature"]) if CFG.get("temperature") is not None else 0,
                          "seed": int(CFG["seed"]), "num_ctx": int(CFG.get("num_ctx", 4096)),
                          "num_predict": int(CFG.get("max_tokens", 500))}}
    if model.startswith("qwen3"):
        kwargs["think"] = False          # qwen3 only; gemma3 has no thinking mode
        messages[-1]["content"] += "\n/no_think"   # soft switch for hybrid qwen3 builds
    t0 = time.time()
    resp = chat_fn(**kwargs)
    answer = clean_answer(resp["message"]["content"])
    return {"question": question, "answer": answer, "model": model, "level": level,
            "rag": use_rag, "memory": bool(memory_text), "memory_text": memory_text,
            "sources": [{"book": h["book"], "page": h["page"], "score": h["score"]} for h in excerpts],
            "excerpts": [h["text"] for h in excerpts],     # kept for the faithfulness check (private runs only)
            "seconds": round(time.time() - t0, 1)}


def log_turn(turn, mode):
    Path("logs").mkdir(exist_ok=True)
    rec = dict(turn, mode=mode, time=datetime.now().isoformat(timespec="seconds"))
    with open(Path("logs") / f"tutor_{date.today()}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def save_session(history, model, learner):
    """End of a session in memory mode: extract facts and store them."""
    if not history:
        return
    import memory as M
    print("(Ich speichere Notizen über dich …)")
    for action, text in M.end_session(history, model, learner):
        print(f"  {'neu' if action == 'new' else 'bekannt'}: {text}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=CFG["chat_models"][0])
    ap.add_argument("--level", default="B1", choices=["A1", "A2", "B1", "B2", "C1"])
    ap.add_argument("--no-rag", action="store_true", help="model alone, no textbook retrieval")
    ap.add_argument("--memory", action="store_true", help="retrieval plus learner memory (C2)")
    ap.add_argument("--learner", default="default", help="name of the learner whose memory is used")
    a = ap.parse_args()
    if a.memory and a.no_rag:
        raise SystemExit("--memory builds on retrieval (C2 = C1 + memory). Remove --no-rag.")
    mode = "C0" if a.no_rag else ("C2" if a.memory else "C1")
    print(f"German tutor | model {a.model} | level {a.level} | mode {mode}. /reset, /quit"
          + (", /memory, /forget N|all" if a.memory else ""))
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
            if a.memory:
                save_session(history, a.model, a.learner)
            history = []
            print("(Gespräch zurückgesetzt)")
            continue
        if a.memory and q == "/memory":
            import memory as M
            rows = M.list_facts(a.learner)
            print(f"({len(rows)} Notizen)")
            for n, r in enumerate(rows, 1):
                print(f"{n:>2}. [{r['type']}] {r['text']} (x{r['count']})")
            continue
        if a.memory and q.startswith("/forget"):
            import memory as M
            arg = q.split(maxsplit=1)[1] if " " in q else ""
            print(f"({M.forget(arg, a.learner) if arg else 0} gelöscht)  Benutze: /forget N  oder  /forget all")
            continue
        memory_text = ""
        if a.memory:
            import memory as M
            memory_text = M.format_memory(M.recall(q, learner=a.learner))
        turn = ask(q, a.model, a.level, use_rag=not a.no_rag, history=history, memory_text=memory_text)
        print(f"\nTutor: {turn['answer']}")
        if memory_text:
            print("\n  Notizen benutzt:\n  " + memory_text.replace("\n", "\n  "))
        if turn["sources"]:
            print("\n  Quellen: " + "; ".join(f"{s['book']} S.{s['page']}" for s in turn["sources"]))
        print(f"  ({turn['seconds']} s)")
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": turn["answer"]}]
        log_turn(turn, mode)
    if a.memory:
        save_session(history, a.model, a.learner)


if __name__ == "__main__":
    main()
