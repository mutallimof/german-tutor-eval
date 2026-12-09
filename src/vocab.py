"""Spot translation questions in the learner's message and turn them into vocabulary entries.

detect_translation("Was heißt 'Fahrrad' auf Englisch?")  ->  "Fahrrad"
extract_vocab("Fahrrad", model, chat_fn)                  ->  {"de": "das Fahrrad", "en": "bicycle", "example": "..."}
"""
import json
import re

Q = r"[\"'„“”‚‘’«»]?"          # optional quote mark

PATTERNS = [
    rf"was\s+(?:heißt|heisst|bedeutet)\s+{Q}(.+?){Q}\s*(?:auf\s+(?:englisch|deutsch))?\s*[?.!]*$",
    rf"(?:übersetze|uebersetze|übersetz)\s+(?:mir\s+)?{Q}(.+?){Q}\s*(?:(?:ins|auf|in)\s+\w+)?\s*[?.!]*$",
    rf"translate\s+{Q}(.+?){Q}\s*(?:(?:to|into)\s+\w+)?\s*[?.!]*$",
    rf"what\s+does\s+{Q}(.+?){Q}\s+mean\s*[?.!]*$",
    rf"what\s+is\s+(?:the\s+)?(?:german|english)\s+(?:word\s+)?for\s+{Q}(.+?){Q}\s*[?.!]*$",
    rf"how\s+(?:do\s+you|to|can\s+i)\s+say\s+{Q}(.+?){Q}\s+in\s+(?:german|english)\s*[?.!]*$",
    rf"wie\s+sagt\s+man\s+{Q}(.+?){Q}\s+(?:auf|in)\s+(?:deutsch|englisch)\s*[?.!]*$",
    rf"what\s+is\s+{Q}(.+?){Q}\s+in\s+(?:german|english)\s*[?.!]*$",
]
STRIP = " \t\"'„“”‚‘’«»"

SCHEMA = {"type": "object",
          "properties": {"de": {"type": "string"}, "en": {"type": "string"}, "example": {"type": "string"}},
          "required": ["de", "en", "example"]}


def detect_translation(message):
    """Return the word or phrase the learner wants translated, or None. At most 4 words."""
    text = message.strip()
    for p in PATTERNS:
        m = re.search(p, text, flags=re.I)
        if m:
            term = m.group(1).strip(STRIP)
            if term and len(term.split()) <= 4:
                return term
    return None


def extract_vocab(term, model, chat_fn=None):
    """Ask the model for a dictionary entry as JSON. Returns a dict or None if it fails."""
    if chat_fn is None:
        import ollama
        chat_fn = ollama.chat
    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Du bist ein Wörterbuch Deutsch-Englisch. Antworte nur mit JSON."},
            {"role": "user", "content": (
                f'Begriff: "{term}". Gib das deutsche Wort (bei Nomen mit Artikel), die englische '
                "Übersetzung und einen kurzen, einfachen deutschen Beispielsatz.")}],
        "format": SCHEMA,
        "options": {"temperature": 0, "seed": 42},
    }
    if model.startswith("qwen3"):
        kwargs["think"] = False
    try:
        data = json.loads(chat_fn(**kwargs)["message"]["content"])
        de, en = str(data["de"]).strip(), str(data["en"]).strip()
        if not de or not en or len(de) > 60 or len(en) > 120:
            return None
        return {"de": de, "en": en, "example": str(data.get("example", "")).strip()}
    except Exception:
        return None
