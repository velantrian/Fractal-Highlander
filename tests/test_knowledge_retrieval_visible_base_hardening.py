"""Knowledge retrieval visible-base hardening (2026-12-15 pass).

knowledge/retrieval.py predated the visible-base wave: a punctuation-only
query ("...", "---", "...|...") counted P as visible and attested a
search; punctuation/blank-only item text was delivered and receipted as
knowledge; "..." attested a uuid/group; blank-glyph (U+115F) and
Mc-virama (U+A9C0) suffixes minted invisible uuid twins and slipped
"unknown"+blank past the Unknown filter; a phantom summary hid real
content behind it.
"""
import asyncio

import pytest

from knowledge.retrieval import _search_knowledge, search_knowledge


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records):
        self.records = records
        self.calls = 0

    async def execute_query(self, cypher, **kw):
        self.calls += 1
        return _Result(self.records)


class _G:
    def __init__(self, records):
        self.driver = _Driver(records)


def _row(**kw):
    row = {"kind": "Entity", "uuid": "u-1", "group_id": None,
           "name": "Alpha", "summary": "real fact", "content": None,
           "source_description": None, "score": 1.0}
    row.update(kw)
    return row


def run_both(records, query="alpha", **kw):
    return asyncio.run(_search_knowledge(
        _G(records), query, limit=kw.get("limit", 10),
        group_id=kw.get("group_id")))


@pytest.mark.parametrize("query", ["...", "---", "***", "///", "|",
                                   "...|...", "$", "\u115f", "\ua9c0"])
def test_phantom_query_never_reaches_driver(query):
    graph = _G([_row()])
    assert asyncio.run(search_knowledge(graph, query)) == []
    assert graph.driver.calls == 0


@pytest.mark.parametrize("query", ["café", "\U0001f600", "42", "$100", "Велан"])
def test_visible_query_still_searches(query):
    graph = _G([_row()])
    assert len(asyncio.run(search_knowledge(graph, query))) == 1
    assert graph.driver.calls == 1


def test_phantom_uuid_and_invisible_twins_refused():
    rows = [_row(uuid="..."), _row(uuid="u-1\u115f"), _row(uuid="u-2\ua9c0"),
            _row(uuid="u-3\u0378"), _row(uuid="café")]
    items, delivered = run_both(rows)
    assert [i["uuid"] for i in items] == ["café"]
    assert [d["uuid"] for d in delivered] == ["café"]


def test_phantom_group_renders_none_without_receipt():
    items, delivered = run_both([_row(group_id="...")])
    assert [(i["uuid"], i["group_id"]) for i in items] == [("u-1", None)]
    assert delivered == []
    with pytest.raises(ValueError):
        run_both([], group_id="...")


def test_unknown_blank_and_virama_twins_refused():
    rows = [_row(name="unknown\u115f"), _row(uuid="u-2", name="unknown\ua9c0"),
            _row(uuid="u-3", name="Alpha")]
    items, _ = run_both(rows)
    assert [i["uuid"] for i in items] == ["u-3"]


def test_phantom_summary_falls_through_without_receipt():
    for summary in ("...", "\u115f\u17b4", "---"):
        items, delivered = run_both(
            [_row(summary=summary, content="real content")])
        assert [i["text"] for i in items] == ["real content"]
        assert delivered == []  # verify-pick is the phantom summary


def test_all_phantom_text_refused_emoji_and_keycap_kept():
    items, _ = run_both([_row(summary="...", content="---", name="***")])
    assert items == []
    items, delivered = run_both([_row(summary="\U0001f600")])
    assert [i["text"] for i in items] == ["\U0001f600"]
    assert len(delivered) == 1
    items, _ = run_both([_row(summary="1\ufe0f\u20e3")])
    assert [i["text"] for i in items] == ["1"]
