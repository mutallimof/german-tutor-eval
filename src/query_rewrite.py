"""Query rewriting: before retrieval, the chat model names the grammar topic of the learner's task in a few words.

A gap sentence looks like an exercise, not like the explanation that teaches the rule, so searching with the
sentence alone finds other exercises. The topic words (for example "Perfekt mit sein") find the explanation.
The rewritten query is  "<topic>. <original sentence>".
"""
import re

PROMPT = ("Du hilfst bei der Suche in einem Deutsch-Lehrbuch. Nenne das grammatische Thema der folgenden Aufgabe "
          "als kurzes Stichwort (höchstens 5 Wörter, auf Deutsch, zum Beispiel: Perfekt mit sein und haben). "
          "Antworte nur mit dem Stichwort.\n\nAufgabe: {task}")


def build_prompt(task):
    return PROMPT.format(task=task)


def clean_topic(text, max_words=8):
    """First non-empty line, without quotes, bullets or a leading label, cut to max_words words."""
    line = next((l.strip() for l in text.splitlines() if l.strip()), "")
    line = re.sub(r"^(stichwort|thema)\s*[:\-]\s*", "", line.strip("-•*\"'„“ ").strip(), flags=re.I)
    return " ".join(line.strip("\"'„“”*. ").split()[:max_words])


def rewrite(task, model, chat_fn=None):
    """Returns the topic words ('' if the model gave nothing usable)."""
    if chat_fn is None:
        import ollama
        chat_fn = ollama.chat
    kwargs = {"model": model, "messages": [{"role": "user", "content": build_prompt(task)}],
              "options": {"temperature": 0, "seed": 42, "num_predict": 30}}
    if model.startswith("qwen3"):
        kwargs["think"] = False
    return clean_topic(chat_fn(**kwargs)["message"]["content"])


def rewritten_query(task, model, chat_fn=None):
    topic = rewrite(task, model, chat_fn)
    return f"{topic}. {task}" if topic else task
