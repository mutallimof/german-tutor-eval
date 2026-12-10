"""Tutor tests with fake chat and retrieval functions, so Ollama is not needed."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tutor  # noqa: E402

HITS = [{"text": "Der Dativ antwortet auf die Frage wem.", "book": "begegnungen_a2", "level": "A2",
         "kind": "book", "page": 45, "score": 0.8}]


def fake_retrieve(q, k=5, level=None):
    return HITS


class FakeChat:
    def __init__(self, content="Antwort"):
        self.calls, self.content = [], content

    def __call__(self, **kw):
        self.calls.append(kw)
        return {"message": {"content": self.content}}


def test_qwen3_gets_think_false_gemma_does_not():
    c = FakeChat()
    tutor.ask("Was ist Dativ?", "qwen3:4b", "A2", chat_fn=c, retrieve_fn=fake_retrieve)
    tutor.ask("Was ist Dativ?", "gemma3:4b", "A2", chat_fn=c, retrieve_fn=fake_retrieve)
    assert c.calls[0]["think"] is False
    assert "think" not in c.calls[1]


def test_prompt_order_system_then_excerpts_then_question():
    c = FakeChat()
    tutor.ask("Was ist Dativ?", "gemma3:4b", "B1", chat_fn=c, retrieve_fn=fake_retrieve)
    msgs = c.calls[0]["messages"]
    assert msgs[0]["role"] == "system" and "auf Deutsch" in msgs[0]["content"]
    user = msgs[-1]["content"]
    assert user.index("Textbuch-Auszüge") < user.index("Frage des Lernenden")
    assert "Seite 45" in user


def test_no_rag_has_no_excerpts_and_no_retrieval():
    c = FakeChat()

    def boom(*a, **k):
        raise AssertionError("retrieval must not run with use_rag=False")

    t = tutor.ask("Was ist Dativ?", "gemma3:4b", "A1", use_rag=False, chat_fn=c, retrieve_fn=boom)
    assert "Textbuch-Auszüge" not in c.calls[0]["messages"][-1]["content"]
    assert t["sources"] == [] and t["rag"] is False


def test_think_block_is_removed_and_seed_is_fixed():
    c = FakeChat("<think>geheim</think>Hallo!")
    t = tutor.ask("Hallo", "qwen3:4b", "A1", use_rag=False, chat_fn=c)
    assert t["answer"] == "Hallo!"
    assert c.calls[0]["options"]["seed"] == 42


def test_history_is_limited():
    hist = [{"role": "user", "content": str(i)} for i in range(20)]
    msgs = tutor.build_messages("x", "A1", [], hist)
    assert len(msgs) == 1 + tutor.MAX_HISTORY + 1


def test_lone_closing_think_tag_is_cut():
    c = FakeChat("Okay, let me think...\n</think>\nBei manchen Verben.")
    t = tutor.ask("Hallo", "qwen3:4b", "A1", use_rag=False, chat_fn=c)
    assert t["answer"] == "Bei manchen Verben."


def test_no_rag_prompt_forbids_pages_rag_prompt_hides_them_from_text():
    assert "keine Buchtitel" in tutor.system_prompt("A2", rag=False)
    assert "Textbuch-Auszüge" not in tutor.system_prompt("A2", rag=False)
    assert "keine Seitenzahlen in die Antwort" in tutor.system_prompt("A2", rag=True)


def test_answer_length_is_capped():
    c = FakeChat()
    tutor.ask("Hallo", "gemma3:4b", "A1", use_rag=False, chat_fn=c)
    assert c.calls[0]["options"]["num_predict"] == 500


def test_english_question_gets_english_hint_german_does_not():
    assert tutor.is_english('Explain the difference between "dem" and "den" in English.')
    assert not tutor.is_english("Was ist der Unterschied zwischen wenn und als?")
    assert not tutor.is_english('Was heißt "Feierabend" auf Englisch?')
    c = FakeChat()
    tutor.ask('Explain the difference between "dem" and "den" in English.', "gemma3:4b", "A2",
              use_rag=False, chat_fn=c)
    assert "answer in English" in c.calls[0]["messages"][-1]["content"]


def test_rag_prompt_forbids_copying_exercises():
    assert "Kopiere keine Aufgaben" in tutor.system_prompt("A2", rag=True)
