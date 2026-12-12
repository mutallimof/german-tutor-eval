import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from judge import agreement, build_prompt, judge_answer, parse_score, quadratic_kappa  # noqa: E402

ITEM = {"level": "A2", "question": "Sabine schminkt ___.", "answer": "sich", "alt_answers": []}


def test_parse_score_reads_json_and_falls_back():
    assert parse_score('{"score": 2, "reason": "korrekt"}') == (2, "korrekt")
    assert parse_score("Score: 1")[0] == 1
    assert parse_score("keine Ahnung")[0] is None
    assert parse_score('{"score": 7}')[0] is None


def test_prompt_contains_item_answer_and_gold():
    p = build_prompt(ITEM, "Antwort: sich")
    assert "Sabine schminkt ___." in p and "Antwort: sich" in p and "sich" in p


def test_judge_answer_uses_the_chat_function():
    fake = lambda **kw: {"message": {"content": '{"score": 1, "reason": "x"}'}}
    assert judge_answer(ITEM, "Antwort: sich", "qwen3:4b", chat_fn=fake) == (1, "x")


def test_kappa_and_agreement():
    assert quadratic_kappa([0, 1, 2, 2], [0, 1, 2, 2]) == 1.0
    assert quadratic_kappa([0, 0, 2, 2], [2, 2, 0, 0]) < 0
    r = agreement([0, 1, 2], [0, 2, 2])
    assert r["exact"] == 2 / 3 and r["within_1"] == 1.0
