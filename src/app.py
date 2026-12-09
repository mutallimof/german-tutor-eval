"""Local web interface for the German tutor: Chat, Vocabulary, Notes.

Run from the project root, with Ollama running and the index built:
    pip install gradio
    python src/app.py
It opens in your browser at http://127.0.0.1:7860 and only works on your own computer.

- Chat: pick any model you have in Ollama, pick your level, switch the textbook on or off.
- Vocabulary: when you ask "Was heißt ...?" or "translate ...", the word is added automatically.
  You can also add words yourself and practise them as flashcards.
- Notes: grammar explanations are saved automatically; you can also save any answer yourself.
"""
import gradio as gr

import learner_store as store
from tutor import CFG, ask, log_turn
from vocab import detect_translation, extract_vocab

GRAMMAR_WORDS = ["dativ", "akkusativ", "genitiv", "nominativ", "perfekt", "präteritum", "futur", "passiv",
                 "konjunktiv", "relativ", "präposition", "nebensatz", "hauptsatz", "artikel", "adjektiv",
                 "deklination", "konjugation", "modalverb", "trennbar", "reflexiv", "imperativ", "komparativ",
                 "wortstellung", "satzbau", "konjunktion", "pronomen", "grammatik", "unterschied"]
LEVELS = ["A1", "A2", "B1", "B2", "C1"]


def installed_models():
    try:
        import ollama
        names = [getattr(m, "model", None) or m["model"] for m in ollama.list()["models"]]
        names = [n for n in names if "bge" not in n and "embed" not in n]
        return names or list(CFG["chat_models"])
    except Exception:
        return list(CFG["chat_models"])


def as_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def clean_history(history):
    out = []
    for m in history:
        text = as_text(m["content"]).split("\n\n*Quellen:")[0].split("\n\n➕")[0].split("\n\n📝")[0]
        out.append({"role": m["role"], "content": text})
    return out


def respond(message, history, model, level, use_rag, auto_vocab, auto_notes):
    history = list(history or [])
    if not message.strip():
        yield history, ""
        return
    history.append({"role": "user", "content": message})
    yield history, ""
    try:
        turn = ask(message, model, level, use_rag=use_rag, history=clean_history(history[:-1]))
        log_turn(turn, "app-C1" if use_rag else "app-C0")
        text = turn["answer"]
        if turn["sources"]:
            seen = dict.fromkeys(f"{s['book']} S.{s['page']}" for s in turn["sources"])
            text += "\n\n*Quellen: " + "; ".join(seen) + "*"
    except Exception as e:                      # index missing, Ollama not running, ...
        text = f"⚠️ Fehler: {e}\n\nLäuft Ollama? Ist der Index gebaut (embed_index.py)? Sonst schalte das Textbuch aus."
        history.append({"role": "assistant", "content": text})
        yield history, ""
        return
    low = message.lower()
    term = detect_translation(message) if auto_vocab else None
    if term:
        entry = extract_vocab(term, model)
        if entry and store.add_vocab(entry["de"], entry["en"], entry["example"], level):
            text += f"\n\n➕ Vokabeln: {entry['de']} = {entry['en']}"
    elif auto_notes and any(w in low for w in GRAMMAR_WORDS):
        store.add_note(message[:60], turn["answer"], level)
        text += "\n\n📝 Als Notiz gespeichert."
    history.append({"role": "assistant", "content": text})
    yield history, ""


# ---------- vocabulary and notes helpers ----------
def vocab_rows():
    return [[w["de"], w["en"], w["example"], w["asked"], w["known"], w["again"]] for w in store.list_vocab()]


def note_choices():
    return [f"{n['id']}: {n['title']}" for n in store.list_notes()]


def refresh():
    return vocab_rows(), gr.update(choices=note_choices())


def add_word(de, en):
    store.add_vocab(de, en)
    return vocab_rows(), "", ""


def delete_word(de):
    store.delete_vocab(de)
    return vocab_rows(), ""


def export_words():
    return f"Gespeichert: {store.export_vocab_csv()}"


STATE_WORD = {"w": None}


def next_word():
    w = store.next_review()
    STATE_WORD["w"] = w
    return ("Noch keine Wörter." if not w else f"### {w['de']}"), ""


def show_word():
    w = STATE_WORD["w"]
    return "" if not w else f"**{w['en']}**\n\n_{w['example']}_"


def rate_word(knew):
    w = STATE_WORD["w"]
    if w:
        store.mark_review(w["de"], knew)
    return next_word() + (vocab_rows(),)


def show_note(choice):
    if not choice:
        return ""
    nid = int(choice.split(":")[0])
    for n in store.list_notes():
        if n["id"] == nid:
            return f"## {n['title']}\n\n{n['body']}\n\n_{n['level']} · {n['created']}_"
    return ""


def add_note_manual(title, body):
    store.add_note(title, body)
    return gr.update(choices=note_choices()), "", ""


def delete_note(choice):
    if choice:
        store.delete_note(int(choice.split(":")[0]))
    return gr.update(choices=note_choices(), value=None), ""


def save_last_answer(history, level):
    answers = [m for m in (history or []) if m["role"] == "assistant"]
    users = [m for m in (history or []) if m["role"] == "user"]
    if not answers:
        return gr.update(choices=note_choices())
    body = clean_history([answers[-1]])[0]["content"]
    store.add_note(as_text(users[-1]["content"])[:60] if users else "Notiz", body, level)
    return gr.update(choices=note_choices())


def build():
    models = installed_models()
    with gr.Blocks(title="Deutsch-Tutor") as demo:
        gr.Markdown("# Deutsch-Tutor\nLokal, privat, mit deinen Lehrbüchern.")
        with gr.Row():
            model = gr.Dropdown(models, value=models[0], label="Modell (aus Ollama)", scale=2)
            level = gr.Dropdown(LEVELS, value="B1", label="Niveau", scale=1)
            use_rag = gr.Checkbox(True, label="Lehrbücher benutzen", scale=1)
            auto_vocab = gr.Checkbox(True, label="Übersetzungen → Vokabeln", scale=1)
            auto_notes = gr.Checkbox(True, label="Grammatik → Notizen", scale=1)
        with gr.Tabs():
            with gr.Tab("Chat"):
                chat = gr.Chatbot(height=460, label="Gespräch")
                box = gr.Textbox(placeholder="Frage auf Deutsch oder Englisch, Enter zum Senden", show_label=False)
                with gr.Row():
                    save_btn = gr.Button("Letzte Antwort als Notiz speichern")
                    clear_btn = gr.Button("Neues Gespräch")
            with gr.Tab("Vokabeln"):
                table = gr.Dataframe(headers=["Deutsch", "Englisch", "Beispiel", "gefragt", "gewusst", "nochmal"],
                                     value=vocab_rows(), interactive=False)
                with gr.Row():
                    de_in, en_in = gr.Textbox(label="Deutsch"), gr.Textbox(label="Englisch")
                    add_btn = gr.Button("Wort hinzufügen")
                with gr.Row():
                    del_in = gr.Textbox(label="Wort löschen (Deutsch genau eintippen)")
                    del_btn = gr.Button("Löschen")
                    exp_btn = gr.Button("Als CSV speichern")
                exp_out = gr.Markdown()
                gr.Markdown("### Üben")
                card = gr.Markdown()
                answer = gr.Markdown()
                with gr.Row():
                    nxt, shw = gr.Button("Nächstes Wort"), gr.Button("Zeigen")
                    knew, again = gr.Button("Wusste ich"), gr.Button("Nochmal")
            with gr.Tab("Notizen"):
                picker = gr.Dropdown(note_choices(), label="Notiz wählen")
                body = gr.Markdown()
                del_note = gr.Button("Notiz löschen")
                gr.Markdown("### Neue Notiz")
                nt_title, nt_body = gr.Textbox(label="Titel"), gr.Textbox(label="Text", lines=4)
                nt_add = gr.Button("Notiz hinzufügen")

        inputs = [box, chat, model, level, use_rag, auto_vocab, auto_notes]
        box.submit(respond, inputs, [chat, box]).then(refresh, None, [table, picker])
        clear_btn.click(lambda: ([], ""), None, [chat, box])
        save_btn.click(save_last_answer, [chat, level], picker)
        add_btn.click(add_word, [de_in, en_in], [table, de_in, en_in])
        del_btn.click(delete_word, del_in, [table, del_in])
        exp_btn.click(export_words, None, exp_out)
        nxt.click(next_word, None, [card, answer])
        shw.click(show_word, None, answer)
        knew.click(lambda: rate_word(True), None, [card, answer, table])
        again.click(lambda: rate_word(False), None, [card, answer, table])
        picker.change(show_note, picker, body)
        nt_add.click(add_note_manual, [nt_title, nt_body], [picker, nt_title, nt_body])
        del_note.click(delete_note, picker, [picker, body])
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", inbrowser=True)
