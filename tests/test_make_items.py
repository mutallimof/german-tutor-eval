import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from make_items import assign_split  # noqa: E402


def fake(n):
    return [{"id": f"x{i:03d}", "level": "A2" if i % 2 else "B1", "topic": f"t{i % 7}"} for i in range(n)]


def test_split_has_exact_dev_size_and_is_repeatable():
    a = assign_split(fake(100), n_dev=30)
    b = assign_split(fake(100), n_dev=30)
    assert sum(i["split"] == "dev" for i in a) == 30
    assert [i["split"] for i in a] == [i["split"] for i in b]


def test_every_big_topic_appears_in_dev_and_test():
    items = assign_split(fake(100), n_dev=30)
    for t in {i["topic"] for i in items}:
        splits = {i["split"] for i in items if i["topic"] == t}
        assert splits == {"dev", "test"}, t
