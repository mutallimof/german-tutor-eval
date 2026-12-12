"""Topic routing: before retrieval, the chat model picks the grammar topic of a task from a CLOSED list.

Free topic naming fails at 4B size (gemma3:4b names the right topic for about 6 of 27 dev items). Choosing a
number from a list is an easier task. The chosen topic names go into the retrieval query, like the oracle
topic does in condition C1T:  "<topic>. <gap sentence>".

The list is a general German grammar taxonomy (A1 to B2). It was not built from the evaluation items.
"""
import re

# (topic name used in the query, short hint shown to the model)
TOPICS = [
    ("Artikel und Nomen", "der, die, das, ein, eine; Genus"),
    ("Plural der Nomen", "die Kinder, die Häuser"),
    ("n-Deklination", "der Student, den Studenten"),
    ("Nominativ und Akkusativ", "Fälle, Akkusativobjekt"),
    ("Dativ", "Dativobjekt, Verben mit Dativ"),
    ("Genitiv", "des Mannes, der Frau"),
    ("Genitivpräpositionen", "wegen, trotz, während, statt"),
    ("Personalpronomen", "ich, mich, mir, er, ihn, ihm"),
    ("Possessivartikel", "mein, dein, sein, ihr"),
    ("Reflexive Verben", "sich waschen, sich freuen, mich, dich, sich"),
    ("Adjektivendungen", "ein großer Mann, die neue Wohnung"),
    ("Komparativ und Superlativ", "größer, am größten"),
    ("Präpositionen mit Dativ", "mit, bei, nach, von, zu, aus"),
    ("Präpositionen mit Akkusativ", "für, durch, ohne, gegen, um"),
    ("Wechselpräpositionen", "in, an, auf, über, unter mit Akkusativ oder Dativ"),
    ("Verben mit Präpositionen", "warten auf, sich ärgern über, denken an"),
    ("Präsens und unregelmäßige Verben", "du fährst, er liest"),
    ("Trennbare und untrennbare Verben", "aufstehen, ich stehe auf, verstehen"),
    ("Modalverben", "können, müssen, wollen, dürfen, sollen"),
    ("Perfekt", "ich habe gearbeitet, ich bin gefahren; Partizip"),
    ("Präteritum", "ich war, er ging, wir kannten"),
    ("Plusquamperfekt", "ich hatte gegessen, nachdem"),
    ("Futur", "ich werde kommen"),
    ("Imperativ", "Komm! Kommen Sie!"),
    ("Passiv Präsens", "wird gemacht"),
    ("Passiv Präteritum und Perfekt", "wurde gemacht, ist gemacht worden"),
    ("Konjunktiv II Wünsche und Hypothesen", "wenn ich Zeit hätte, würde ich"),
    ("Höfliche Bitte und Empfehlung", "könnten Sie, würden Sie, du solltest"),
    ("Negation", "nicht, kein, nie, nichts"),
    ("Hauptsatz und Satzstellung", "Verb an Position 2, Inversion"),
    ("weil, denn, obwohl, deshalb", "Gründe und Gegengründe"),
    ("dass-Sätze", "Ich glaube, dass"),
    ("wenn-Sätze und Konditionalsätze", "wenn, falls"),
    ("Temporale Nebensätze", "als, wenn, während, bevor, nachdem, seit, bis"),
    ("Relativsätze", "der Mann, der; die Frau, die; dessen, deren"),
    ("Infinitiv mit zu", "um zu, ohne zu, statt zu"),
    ("Finalsätze und damit", "damit, um zu"),
    ("indirekte Fragen", "Ich weiß nicht, ob; wann; wo"),
    ("Fragewörter", "wer, was, wo, wann, wie, warum, welche"),
    ("Zeitangaben und Präpositionen", "seit, vor, ab, bis, um, am, im"),
    ("Zahlen, Uhrzeit und Datum", "am dritten Mai, um halb drei"),
    ("Konnektoren und Adverbien", "aber, sondern, trotzdem, außerdem"),
    ("Pronomen derselbe und Demonstrativa", "derselbe, dieser, jener"),
    ("Partizipien als Adjektive", "das kochende Wasser, das gekochte Ei"),
]

NAMES = [n for n, _ in TOPICS]


def build_prompt(task):
    lines = [f"{i}. {n} ({h})" for i, (n, h) in enumerate(TOPICS, 1)]
    return ("Du hilfst bei der Suche in einem Deutsch-Lehrbuch. Wähle aus der Liste das grammatische Thema der "
            "folgenden Aufgabe. Antworte nur mit der Nummer. Bist du unsicher, nenne zwei Nummern, getrennt "
            "durch ein Komma.\n\nThemen:\n" + "\n".join(lines) + f"\n\nAufgabe: {task}\n\nNummer:")


def parse_choice(text, max_topics=2):
    """Up to max_topics distinct topic numbers (1-based) found in the answer, in order; [] if none."""
    out = []
    for m in re.findall(r"\d+", text or ""):
        n = int(m)
        if 1 <= n <= len(TOPICS) and n not in out:
            out.append(n)
        if len(out) == max_topics:
            break
    return out


def route(task, model, chat_fn=None, max_topics=2):
    """Returns the chosen topic names ([] if the model gave nothing usable)."""
    if chat_fn is None:
        import ollama
        chat_fn = ollama.chat
    kwargs = {"model": model, "messages": [{"role": "user", "content": build_prompt(task)}],
              "options": {"temperature": 0, "seed": 42, "num_predict": 12}}
    if model.startswith("qwen3"):
        kwargs["think"] = False
    text = chat_fn(**kwargs)["message"]["content"]
    return [NAMES[n - 1] for n in parse_choice(text, max_topics)]


def routed_query(task, model, chat_fn=None):
    names = route(task, model, chat_fn)
    return f"{' '.join(names)}. {task}" if names else task


# ---- model-free router: nearest topics by embedding similarity (no chat model, no extra generation) ----
_TOPIC_VECS = {}


def route_embed(task, embed_fn, max_topics=2):
    """Topic names whose "name (hint)" text is closest to the task by cosine similarity of embeddings."""
    key = id(embed_fn)
    if key not in _TOPIC_VECS:
        _TOPIC_VECS[key] = embed_fn([f"{n}: {h}" for n, h in TOPICS])
    q = embed_fn([task])[0]

    def cos(a, b):
        na = sum(x * x for x in a) ** 0.5
        nb = sum(x * x for x in b) ** 0.5
        return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0

    ranked = sorted(range(len(TOPICS)), key=lambda i: -cos(q, _TOPIC_VECS[key][i]))
    return [NAMES[i] for i in ranked[:max_topics]]
