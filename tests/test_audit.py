import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_chunks as au


def fake(n):
    return [{"chunk_id": f"b{i}", "book": "bookA" if i % 2 else "goethe_x", "page": i, "text": "x"}
            for i in range(n)]


def test_sample_is_repeatable_and_capped():
    a = au.sample(fake(40), 5, 42)
    b = au.sample(fake(40), 5, 42)
    assert [c["chunk_id"] for c in a] == [c["chunk_id"] for c in b]
    assert len(a) == 10                       # 5 per group, two groups


def test_goethe_files_share_one_group():
    assert au.group_of("goethe_a1_modellsatz") == au.group_of("goethe_b1_wortliste")


def test_report_counts():
    marks = {"1": {"group": "g", "mark": "good"}, "2": {"group": "g", "mark": "broken"},
             "3": {"group": "g", "mark": "cut"}, "4": {"group": "g", "mark": "good"}}
    out = au.report(marks)
    assert "50%" in out and "ALL" in out
