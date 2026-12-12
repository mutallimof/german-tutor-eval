import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from topic_router import NAMES, TOPICS, build_prompt, parse_choice, route, routed_query  # noqa: E402


def test_parse_choice_takes_valid_distinct_numbers_in_order():
    assert parse_choice("12") == [12]
    assert parse_choice("Nummer: 20, 20, 3") == [20, 3]
    assert parse_choice("0 und 999") == []
    assert parse_choice("") == []
    assert parse_choice("1, 2, 3", max_topics=2) == [1, 2]


def test_prompt_lists_every_topic_and_the_task():
    p = build_prompt("Es ___ gut.")
    assert "Es ___ gut." in p
    assert f"{len(TOPICS)}. " in p and "1. Artikel" in p


def test_route_maps_numbers_to_names_and_falls_back():
    fake = lambda **kw: {"message": {"content": "20, 4"}}
    assert route("x", "gemma3:4b", chat_fn=fake) == [NAMES[19], NAMES[3]]
    assert routed_query("Es ___ gut.", "gemma3:4b", chat_fn=fake).endswith(". Es ___ gut.")
    empty = lambda **kw: {"message": {"content": "keine Ahnung"}}
    assert routed_query("Es ___ gut.", "gemma3:4b", chat_fn=empty) == "Es ___ gut."


def test_topic_names_are_unique():
    assert len(NAMES) == len(set(NAMES))


def test_route_embed_picks_the_closest_topics():
    from topic_router import route_embed
    vecs = {}

    def fake(texts):
        out = []
        for t in texts:
            v = [0.0] * len(TOPICS)
            for i, (n, h) in enumerate(TOPICS):
                if t.startswith(n) or t == "Sabine schminkt …":
                    v[i if t != "Sabine schminkt …" else 9] = 1.0   # topic 9 = Reflexive Verben
            out.append(v)
        return out

    assert route_embed("Sabine schminkt …", fake, max_topics=1) == ["Reflexive Verben"]
