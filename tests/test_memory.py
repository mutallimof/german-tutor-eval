"""Memory tests with a fake embedder and a fake chat model, so Ollama is not needed."""
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import memory as M  # noqa: E402
import tutor  # noqa: E402


def fake_embed(texts, dim=128):
    out = []
    for t in texts:
        v = np.zeros(dim)
        for w in re.findall(r"\w+", t.lower()):
            v[zlib.crc32(w.encode()) % dim] += 1
        out.append((v / (np.linalg.norm(v) or 1)).tolist())
    return out


def fake_chat(facts):
    def chat(**kw):
        return {"message": {"content": json.dumps({"facts": facts})}}
    return chat


HIST = [{"role": "user", "content": "Ich gehe in der Schule."},
        {"role": "assistant", "content": "Besser: in die Schule."}]


def test_validate_drops_bad_facts_and_caps_at_five():
    raw = [{"type": "mistake", "text": "Verwechselt Dativ und Akkusativ nach in"},
           {"type": "mistake", "text": "verwechselt dativ und akkusativ nach in"},      # repeat
           {"type": "hobby", "text": "Spielt gern Fußball im Park"},                    # bad type
           {"type": "goal", "text": "kurz"},                                            # too short
           {"type": "goal", "text": "x" * 300},                                         # too long
           {"type": "goal"}, "kein dict", None]
    raw += [{"type": "goal", "text": f"Möchte die B1-Prüfung Nummer {i} bestehen"} for i in range(8)]
    facts = M.validate_facts(raw)
    assert len(facts) == 5
    assert facts[0]["text"] == "Verwechselt Dativ und Akkusativ nach in"
    assert M.validate_facts("kein json") == []


def test_extract_survives_garbage_and_empty_history():
    assert M.extract_facts([], "gemma3:4b", fake_chat([])) == []
    bad = lambda **kw: {"message": {"content": "das ist kein JSON"}}
    assert M.extract_facts(HIST, "gemma3:4b", bad) == []
    good = fake_chat([{"type": "mistake", "text": "Verwechselt Dativ und Akkusativ nach in"}])
    assert M.extract_facts(HIST, "gemma3:4b", good)[0]["type"] == "mistake"


def test_qwen3_extraction_uses_think_false():
    seen = {}
    M.extract_facts(HIST, "qwen3:4b", lambda **kw: seen.update(kw) or {"message": {"content": "{}"}})
    assert seen["think"] is False


def test_dedupe_merges_near_duplicates_and_counts(tmp_path):
    p = str(tmp_path / "mem")
    f1 = {"type": "mistake", "text": "Verwechselt Dativ und Akkusativ nach in"}
    f2 = {"type": "mistake", "text": "Verwechselt Dativ und Akkusativ nach in."}      # same words
    f3 = {"type": "goal", "text": "Bereitet sich auf die B1 Prüfung vor"}
    assert M.add_facts([f1], path=p, embed_fn=fake_embed) == [("new", f1["text"])]
    assert M.add_facts([f2, f3], path=p, embed_fn=fake_embed)[0][0] == "merged"
    rows = M.list_facts(path=p)
    assert len(rows) == 2
    assert rows[0]["count"] == 2 and rows[0]["text"] == f1["text"]      # most seen first


def test_recall_finds_related_fact_first_and_respects_learners(tmp_path):
    p = str(tmp_path / "mem")
    M.add_facts([{"type": "mistake", "text": "Verwechselt Dativ und Akkusativ nach in"},
                 {"type": "preference", "text": "Möchte Erklärungen auf Englisch"},
                 {"type": "goal", "text": "Bereitet sich auf die B1 Prüfung vor"}],
                learner="anna", path=p, embed_fn=fake_embed)
    M.add_facts([{"type": "goal", "text": "Will Dativ in der Arbeit besser benutzen"}],
                learner="ben", path=p, embed_fn=fake_embed)
    hits = M.recall("Wann benutzt man Dativ und Akkusativ nach in?", k=3, learner="anna", path=p, embed_fn=fake_embed)
    assert hits[0]["text"].startswith("Verwechselt Dativ")
    assert all("Arbeit" not in h["text"] for h in hits)                     # ben's fact stays with ben
    assert M.recall("irgendwas", learner="niemand", path=p, embed_fn=fake_embed) == []


def test_recall_is_trimmed_to_the_token_budget(tmp_path):
    p = str(tmp_path / "mem")
    long = [{"type": "goal", "text": ("Lernziel Nummer %d " % i) + "wort " * 28} for i in range(5)]
    M.add_facts(long, path=p, embed_fn=fake_embed, threshold=1.01)
    hits = M.recall("Lernziel wort", k=5, path=p, embed_fn=fake_embed)
    assert sum(len(h["text"]) for h in hits) <= M.RECALL_CHARS


def test_forget_one_and_all(tmp_path):
    p = str(tmp_path / "mem")
    M.add_facts([{"type": "goal", "text": "Bereitet sich auf die B1 Prüfung vor"},
                 {"type": "preference", "text": "Möchte Erklärungen auf Englisch"}], path=p, embed_fn=fake_embed)
    assert M.forget(1, path=p) == 1 and len(M.list_facts(path=p)) == 1
    assert M.forget(9, path=p) == 0
    assert M.forget("all", path=p) == 1 and M.list_facts(path=p) == []


def test_fact_from_session_1_reaches_the_prompt_in_session_2(tmp_path):
    p = str(tmp_path / "mem")
    fact = {"type": "mistake", "text": "Verwechselt Dativ und Akkusativ nach in"}
    M.end_session(HIST, "gemma3:4b", path=p, embed_fn=fake_embed, chat_fn=fake_chat([fact]))
    # session 2: a new chat, a related question
    memory_text = M.format_memory(M.recall("Dativ oder Akkusativ nach in?", path=p, embed_fn=fake_embed))
    sent = {}

    def chat(**kw):
        sent.update(kw)
        return {"message": {"content": "Antwort"}}

    t = tutor.ask("Dativ oder Akkusativ nach in?", "gemma3:4b", "A2", use_rag=False,
                  memory_text=memory_text, chat_fn=chat)
    user = sent["messages"][-1]["content"]
    assert "Verwechselt Dativ und Akkusativ nach in" in user
    assert "gilt das Textbuch" in user                   # textbook wins over memory
    assert t["memory"] is True and fact["text"] in t["memory_text"]


def test_extraction_reads_only_the_learner_not_the_tutor():
    hist = [{"role": "user", "content": "Ich gehe in der Schule."},
            {"role": "assistant", "content": "Du möchtest dich für Bewerbungen verbessern."}]
    text = M.transcript(hist)
    assert "Ich gehe in der Schule." in text
    assert "Bewerbungen" not in text and "Tutor" not in text
