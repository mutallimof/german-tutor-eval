import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bm25 import BM25, fuse, stems  # noqa: E402

DOCS = [
    "Die Negation: Negation mit nicht oder kein. Ich habe keinen Fotoapparat.",
    "Ergänzen Sie die Verben im Präteritum. Der Dirigent wurde 1927 geboren.",
    "Die Nomengruppe: Deklination der Adjektive. Das Zimmer ist kalt.",
]


def test_stems_drop_question_words_and_cut_to_five_letters():
    assert "wann" not in stems("Wann benutzt man kein")
    assert stems("dekliniert") == stems("Deklination")[:1] == ["dekli"]


def test_bm25_finds_exact_word_page():
    bm = BM25(DOCS)
    assert bm.top("Wie dekliniert man Adjektive?")[0] == 2
    assert bm.top("nicht oder kein")[0] == 0


def test_bm25_returns_nothing_without_a_match():
    assert BM25(DOCS).top("Zahnarzt") == []


def test_fuse_puts_ids_found_by_both_lists_first():
    order = [cid for cid, _ in fuse(["a", "b", "c"], ["c", "d", "a"])]
    assert order[0] == "a" and set(order) == {"a", "b", "c", "d"}
