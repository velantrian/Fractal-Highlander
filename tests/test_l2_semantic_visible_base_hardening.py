"""L2 visible-base hardening: phantom entity/id/source spellings.

Probed 2026-12-15: layers/l2_semantic.py refused invisible glyphs but
attested punctuation-only entity names ("...", "///") and ids, and
rendered combining-only (U+0301 U+0301) or punctuation-only source
content as a provenance source the reader cannot inspect. A visible
base beyond the 600-char render cap also attested a punctuation-only
rendered line.
"""
from types import SimpleNamespace

import pytest

from layers.l2_semantic import (
    _clean_entity_name,
    _clean_id,
    _render_source,
    get_l2_semantic_context_with_sources,
)


@pytest.mark.parametrize("name", ["...", "///", "---", "?!.", "…", "· ·"])
def test_punctuation_only_entity_name_refused(name):
    with pytest.raises(ValueError):
        _clean_entity_name(name)


@pytest.mark.parametrize("name", ["Велан", "café", "😀", "123", "a.b", "O'Brien"])
def test_visible_entity_name_kept(name):
    assert _clean_entity_name(name) == name


@pytest.mark.parametrize("value", ["...", "///", "---", "?!.", "…"])
def test_punctuation_only_id_refused(value):
    assert _clean_id(value) == ""


@pytest.mark.parametrize("value", ["abc-1", "😀", "123"])
def test_visible_id_kept(value):
    assert _clean_id(value) == value


@pytest.mark.parametrize(
    "content",
    ["\u0301\u0301", "...", "///", "\u0488", "...\u0301", "." * 700 + "real"],
)
def test_phantom_source_content_renders_empty(content):
    assert _render_source(content) == ""


@pytest.mark.parametrize(
    "content", ["real text", "Велан", "café", "😀", "wait... really"]
)
def test_visible_source_content_kept(content):
    assert _render_source(content) == content


class _Driver:
    def __init__(self, records):
        self.records = records

    async def execute_query(self, query, **params):
        return SimpleNamespace(records=self.records)


def _rec(uuid, content):
    return {
        "uuid": uuid,
        "group_id": "personal",
        "level": 0,
        "members": [
            {
                "uuid": "entity-1",
                "group_id": "personal",
                "tainted": False,
                "provenance": [
                    {
                        "uuid": "ep-1",
                        "group_id": "personal",
                        "origin_class": "owner",
                        "content": content,
                    }
                ],
            }
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["\u0301\u0301", "..."])
async def test_phantom_source_not_in_provenance(content):
    context, source_ids = await get_l2_semantic_context_with_sources(
        SimpleNamespace(driver=_Driver([_rec("comm-1", content)])), "example"
    )
    assert context is None
    assert source_ids == []


@pytest.mark.asyncio
async def test_honest_source_still_in_provenance():
    context, source_ids = await get_l2_semantic_context_with_sources(
        SimpleNamespace(driver=_Driver([_rec("comm-1", "Owner evidence")])),
        "example",
    )
    assert source_ids == ["comm-1", "ep-1"]
    assert "Owner evidence" in context
