"""Chunker, answer-key rule and retrieval, end to end with a fake embedder. No Ollama needed."""
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import chunk as C  # noqa: E402
import embed_index  # noqa: E402
import memory as M  # noqa: E402
import retrieve as R  # noqa: E402
import smoke  # noqa: E402


def fake_embed(texts, dim=128):
    out = []
    for t in texts:
        v = np.zeros(dim)
        for w in re.findall(r"\w+", t.lower()):
            v[zlib.crc32(w.encode()) % dim] += 1
        out.append((v / (np.linalg.norm(v) or 1)).tolist())
    return out


PAGES = [
    {"book": "bookA", "level": "A2", "kind": "book", "page": 3,
     "text": "Der Dativ antwortet auf die Frage wem. " * 5 + "\n\n" + "Der Akkusativ antwortet auf die Frage wen. " * 30},
    {"book": "bookA", "level": "A2", "kind": "book", "page": 4, "text": "x"},                      # too short: dropped
    {"book": "bookA", "level": "A2", "kind": "solution", "page": 9,
     "text": "Lösungen Anhang: 1. dem Mann 2. den Hund 3. der Frau gegeben. Das ist der Schlüssel."},
]


def run_chunker(tmp_path, monkeypatch):
    proc = tmp_path / "processed"
    proc.mkdir()
    with open(proc / "bookA.jsonl", "w", encoding="utf-8") as f:
        for p in PAGES:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    monkeypatch.setattr(C, "PROC", proc)
    C.main()
    read = lambda n: [json.loads(l) for l in open(proc / n, encoding="utf-8")]
    return read("chunks.jsonl"), read("chunks_solutions.jsonl"), proc


def test_chunker_keeps_metadata_on_every_chunk(tmp_path, monkeypatch):
    chunks, _, _ = run_chunker(tmp_path, monkeypatch)
    assert len(chunks) >= 2                                   # the long page was split
    for c in chunks:
        assert {"chunk_id", "book", "level", "kind", "page", "text"} <= set(c)
        assert c["book"] == "bookA" and c["level"] == "A2" and c["page"] == 3
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)     # ids are unique


def test_chunks_are_not_longer_than_size_plus_overlap(tmp_path, monkeypatch):
    chunks, _, _ = run_chunker(tmp_path, monkeypatch)
    assert max(len(c["text"]) for c in chunks) <= C.SIZE + C.OVERLAP + 20


def test_answer_key_pages_never_reach_the_index_file(tmp_path, monkeypatch):
    chunks, solutions, _ = run_chunker(tmp_path, monkeypatch)
    assert solutions and all(s["kind"] == "solution" for s in solutions)
    assert all(c["kind"] != "solution" for c in chunks)
    assert not any("Schlüssel" in c["text"] for c in chunks)


def test_retrieve_returns_exactly_k_items_and_never_a_solution(tmp_path, monkeypatch):
    _, _, proc = run_chunker(tmp_path, monkeypatch)
    idx = str(tmp_path / "idx")
    col = embed_index.build_index(str(proc / "chunks.jsonl"), idx, embed_fn=fake_embed, show_progress=False)
    k = min(2, col.count())
    hits = R.retrieve("Dativ wem", k=k, path=idx, embed_fn=fake_embed)
    assert len(hits) == k
    assert all(h["kind"] != "solution" for h in hits)


def test_smoke_runner_covers_all_conditions_and_cleans_up(tmp_path):
    calls = []

    def fake_ask(q, model, level, use_rag=True, memory_text="", **kw):
        calls.append((use_rag, bool(memory_text)))
        return {"answer": "Eine ausreichend lange Antwort.", "rag": use_rag, "seconds": 1.0,
                "sources": [{"book": "b", "page": 1, "score": 0.5}] if use_rag else []}

    mem = str(tmp_path / "mem")
    rows = smoke.run_smoke("gemma3:4b", "A2", ["Wann benutzt man den Dativ?", "Erkläre den Komparativ."],
                           ask_fn=fake_ask, memory_path=mem, embed_fn=fake_embed,
                           log_path=str(tmp_path / "smoke.csv"), echo=lambda *_: None)
    assert len(rows) == 6 and not any(r["problems"] for r in rows)
    assert calls[:3] == [(False, False), (True, False), (True, True)]      # C0, C1, C2 (memory only in C2)
    assert M.list_facts(smoke.LEARNER, mem) == []                          # throw-away learner removed
    assert (tmp_path / "smoke.csv").exists()


def test_smoke_flags_thinking_text_and_missing_sources():
    bad = {"answer": "<think>hmm</think> ok", "rag": True, "sources": []}
    found = smoke.problems(bad)
    assert "thinking text left in answer" in found and "retrieval returned nothing" in found
