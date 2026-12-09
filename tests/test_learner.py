"""Vocabulary store, translation detection and extraction. No Ollama needed."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import learner_store as S  # noqa: E402
import vocab as V  # noqa: E402


def test_detects_translation_requests():
    cases = {
        "Was heißt 'Fahrrad' auf Englisch?": "Fahrrad",
        "was bedeutet „die Wohnung“?": "die Wohnung",
        "Übersetze Schmetterling ins Englische": "Schmetterling",
        "translate \"butterfly\" to German": "butterfly",
        "What does 'Feierabend' mean?": "Feierabend",
        "How do you say apple in German?": "apple",
        "Wie sagt man \"thank you\" auf Deutsch?": "thank you",
    }
    for q, term in cases.items():
        assert V.detect_translation(q) == term, q


def test_ignores_other_questions():
    for q in ["Wann benutzt man den Dativ?", "Erkläre den Unterschied zwischen wenn und als",
              "Was bedeutet der ganze Satz, den ich gestern im Bus von einem Freund gehört habe?"]:
        assert V.detect_translation(q) is None, q


def test_extract_vocab_parses_json_and_handles_failure():
    good = lambda **kw: {"message": {"content": json.dumps(
        {"de": "das Fahrrad", "en": "bicycle", "example": "Ich fahre mit dem Fahrrad."})}}
    assert V.extract_vocab("Fahrrad", "gemma3:4b", good)["en"] == "bicycle"
    bad = lambda **kw: {"message": {"content": "kein json"}}
    assert V.extract_vocab("x", "gemma3:4b", bad) is None
    seen = {}
    V.extract_vocab("x", "qwen3:4b", lambda **kw: seen.update(kw) or {"message": {"content": "{}"}})
    assert seen["think"] is False


def test_vocab_store_dedupes_and_counts(tmp_path):
    db = tmp_path / "l.db"
    assert S.add_vocab("das Fahrrad", "bicycle", "Beispiel", "A2", path=db)
    S.add_vocab("Das Fahrrad", "bike", path=db)           # same word, other case
    words = S.list_vocab(db)
    assert len(words) == 1 and words[0]["asked"] == 2
    assert not S.add_vocab("", "x", path=db)


def test_review_and_delete(tmp_path):
    db = tmp_path / "l.db"
    S.add_vocab("der Hund", "dog", path=db)
    assert S.next_review(db)["de"] == "der Hund"
    S.mark_review("der Hund", False, path=db)
    S.mark_review("der Hund", True, path=db)
    w = S.list_vocab(db)[0]
    assert (w["known"], w["again"]) == (1, 1)
    S.delete_vocab("der Hund", db)
    assert S.list_vocab(db) == [] and S.next_review(db) is None


def test_notes_and_csv(tmp_path):
    db = tmp_path / "l.db"
    assert S.add_note("Dativ", "Wem? Dem Mann.", "A2", path=db)
    assert not S.add_note("leer", "  ", path=db)
    n = S.list_notes(db)
    assert len(n) == 1 and n[0]["title"] == "Dativ"
    S.add_vocab("der Hund", "dog", "Der Hund bellt.", path=db)
    out = S.export_vocab_csv(str(tmp_path / "v.csv"), path=db)
    assert "der Hund" in Path(out).read_text(encoding="utf-8")
    S.delete_note(n[0]["id"], db)
    assert S.list_notes(db) == []
