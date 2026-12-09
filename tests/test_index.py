"""Index and retrieval tests. They use a fake embedder, so Ollama is not needed."""
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import embed_index  # noqa: E402
import retrieve as R  # noqa: E402


def fake_embed(texts, dim=128):
    out = []
    for t in texts:
        v = np.zeros(dim)
        for w in re.findall(r"\w+", t.lower()):
            v[zlib.crc32(w.encode()) % dim] += 1
        out.append((v / (np.linalg.norm(v) or 1)).tolist())
    return out


ROWS = [
    ("a1_p1_0", "A1", "Der Dativ antwortet auf die Frage wem. Ich gebe dem Mann das Buch."),
    ("b1_p9_0", "B1", "Relativsaetze sind Nebensaetze. Das ist der Mann, dem ich geholfen habe."),
    ("b2_p5_0", "B2", "Der Konjunktiv II drueckt Wuensche und irreale Bedingungen aus."),
    ("all_p3_0", "ALL", "Praepositionen mit dem Dativ: aus, bei, mit, nach, seit, von, zu."),
]


def make_index(tmp_path):
    f = tmp_path / "chunks.jsonl"
    with open(f, "w", encoding="utf-8") as fh:
        for cid, lvl, text in ROWS:
            fh.write(json.dumps({"chunk_id": cid, "book": "b_" + lvl, "level": lvl,
                                 "kind": "book", "page": 1, "text": text}) + "\n")
    idx = str(tmp_path / "idx")
    embed_index.build_index(str(f), idx, embed_fn=fake_embed, show_progress=False)
    return f, idx


def test_build_is_resumable(tmp_path):
    f, idx = make_index(tmp_path)
    col = embed_index.build_index(str(f), idx, embed_fn=fake_embed, show_progress=False)
    assert col.count() == len(ROWS)          # second run adds nothing


def test_retrieve_finds_relevant_chunk(tmp_path):
    _, idx = make_index(tmp_path)
    hits = R.retrieve("Konjunktiv II Wuensche", k=1, path=idx, embed_fn=fake_embed)
    assert hits[0]["level"] == "B2"


def test_level_filter_excludes_higher_levels(tmp_path):
    _, idx = make_index(tmp_path)
    hits = R.retrieve("Konjunktiv II Wuensche", k=4, level="A2", path=idx, embed_fn=fake_embed)
    assert all(h["level"] in ("A1", "A2", "ALL") for h in hits)
    assert not any(h["level"] == "B2" for h in hits)


def test_result_fields(tmp_path):
    _, idx = make_index(tmp_path)
    h = R.retrieve("Dativ", k=1, path=idx, embed_fn=fake_embed)[0]
    assert {"text", "book", "level", "kind", "page", "score"} <= set(h)
