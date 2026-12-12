import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import lq_eval  # noqa: E402
import lq_judge  # noqa: E402

Q = {"id": "lq-001", "level": "A2", "question": "Wann benutze ich dass?", "key_points": ["Nebensatz", "Verb am Ende"]}
LEARNERS = [{"id": "L1", "level": "A2", "facts": [{"text": "Möchte kurze Erklärungen"}]},
            {"id": "L3", "level": "A2", "facts": [{"text": "Möchte Übungsfragen"}]},
            {"id": "L2", "level": "B1", "facts": [{"text": "x"}]}]
FAKE_CHAT = lambda **kw: {"message": {"content": "Antwort."}}
FAKE_RET = lambda q, k=None, level=None: [{"book": "b", "page": 3, "score": 0.5, "text": "Regel"}]


def test_questions_file_is_valid():
    qs = lq_eval.load_questions()
    assert len(qs) == 42 and len({q["id"] for q in qs}) == 42
    assert all(q["key_points"] and q["level"] in ("A2", "B1") for q in qs)


def test_memory_matches_level_and_rotates():
    assert lq_eval.memory_for(0, "A2", LEARNERS)[0] == "L1"
    assert lq_eval.memory_for(1, "A2", LEARNERS)[0] == "L3"
    assert lq_eval.memory_for(0, "B1", LEARNERS)[0] == "L2"


def test_run_one_conditions():
    c0 = lq_eval.run_one(Q, 0, "C0", "gemma3:4b", LEARNERS, FAKE_CHAT, FAKE_RET)
    c1 = lq_eval.run_one(Q, 0, "C1", "gemma3:4b", LEARNERS, FAKE_CHAT, FAKE_RET)
    c2 = lq_eval.run_one(Q, 0, "C2", "gemma3:4b", LEARNERS, FAKE_CHAT, FAKE_RET)
    assert c0["sources"] == [] and c1["sources"] and c2["memory_learner"] == "L1" and not c1["memory_learner"]


def test_lq_judge_prompt_and_score():
    assert "Verb am Ende" in lq_judge.build_prompt(Q, "Antwort")
    fake = lambda **kw: {"message": {"content": '{"score": 2, "reason": "ok"}'}}
    assert lq_judge.judge_answer(Q, "Antwort", "qwen3:4b", chat_fn=fake) == (2, "ok")
