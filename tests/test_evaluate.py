import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from evaluate import bootstrap_ci, extract_answer, first_hit_rank, hit_metrics, is_correct  # noqa: E402

ITEM = {"question": "Es ___ gut, wenn du mehr schläfst.", "answer": "wäre", "alt_answers": ["ware"],
        "level": "A2", "explain_pages": [93, 82]}


def test_extract_answer_handles_bold_and_prefix():
    assert extract_answer("**wäre**\nWeil Konjunktiv II.") == "wäre"
    assert extract_answer("Antwort: wäre\nErklärung") == "wäre"
    assert extract_answer("\n\nwäre") == "wäre"


def test_is_correct_exact_alt_and_filled_sentence():
    assert is_correct(ITEM, "wäre\nKonjunktiv II")
    assert is_correct(ITEM, "Wäre.\nx")
    assert is_correct(ITEM, "Es wäre gut, wenn du mehr schläfst.\nErklärung")
    assert not is_correct(ITEM, "würde\nKonjunktiv II")
    assert not is_correct(ITEM, "Die Antwort ist nicht klar, aber wäre vielleicht richtig.")


def test_is_correct_multiword_answer():
    it = {"question": "Nachdem er ___ (betreten).", "answer": "betreten hatte", "level": "B1"}
    assert is_correct(it, "betreten hatte\nPlusquamperfekt")
    assert not is_correct(it, "betreten\nx")


def test_hit_rank_needs_right_book_and_page():
    hits = [{"book": "begegnungen_b1_kursarbeitsbuch", "page": 93},
            {"book": "begegnungen_a2_kursarbeitsbuch", "page": 82}]
    assert first_hit_rank(hits, ITEM) == 2          # page 93 in the B1 book does not count for an A2 item
    assert first_hit_rank(hits[:1], ITEM) is None


def test_hit_metrics_and_bootstrap():
    m = hit_metrics([1, 3, None, None])
    assert m["hit@1"] == 0.25 and m["hit@3"] == 0.5 and m["hit@10"] == 0.5
    assert abs(m["MRR"] - (1 + 1 / 3) / 4) < 1e-9
    mean, lo, hi = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1, 0, 1], n=2000)
    assert lo <= mean <= hi and abs(mean - 0.7) < 1e-9


def test_antwort_line_is_found_anywhere_in_the_answer():
    assert is_correct(ITEM, "Okay, hier die Lösung.\nAntwort: wäre\nKonjunktiv II.")
    assert extract_answer("Hallo\n**Antwort:** wäre") == "wäre"
    assert not is_correct(ITEM, "Antwort: würde\nKonjunktiv II")


def test_ending_gap_accepts_the_whole_word():
    item = {"question": "Der Arzt kümmert sich um den Patient___.", "answer": "en"}
    assert is_correct(item, "Antwort: Patienten.\n\nErklärung: ...")
    assert is_correct(item, "Antwort: en")
    assert not is_correct(item, "Antwort: Patient")


def test_answer_may_repeat_words_of_the_sentence_around_the_gap():
    item = {"question": "Ach, wenn der Diamantring doch billiger ___!", "answer": "wäre"}
    assert is_correct(item, "Antwort: billiger wäre!\n\nErklärung: ...")
    assert not is_correct(item, "Antwort: billiger\n\nErklärung: ...")
    assert not is_correct(item, "Antwort: Ring wäre\n\nErklärung: ...")
