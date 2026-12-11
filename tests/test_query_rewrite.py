import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from query_rewrite import build_prompt, clean_topic, rewritten_query  # noqa: E402


def test_clean_topic_strips_labels_quotes_and_length():
    assert clean_topic('Stichwort: "Perfekt mit sein"\nErklärung') == "Perfekt mit sein"
    assert clean_topic("- Genitiv Präpositionen.") == "Genitiv Präpositionen"
    assert len(clean_topic("a b c d e f g h i j k").split()) == 8
    assert clean_topic("   \n") == ""


def test_prompt_contains_the_task():
    assert "Es ___ gut." in build_prompt("Es ___ gut.")


def test_rewritten_query_uses_model_topic_and_falls_back():
    fake = lambda **kw: {"message": {"content": "Konjunktiv II"}}
    assert rewritten_query("Es ___ gut.", "gemma3:4b", chat_fn=fake) == "Konjunktiv II. Es ___ gut."
    empty = lambda **kw: {"message": {"content": ""}}
    assert rewritten_query("Es ___ gut.", "gemma3:4b", chat_fn=empty) == "Es ___ gut."
