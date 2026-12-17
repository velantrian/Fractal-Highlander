"""L2 invisible twins + seen-set poisoning.

Probed 2026-12-15: private-use/noncharacter/braille-blank/object-
replacement/Hangul-filler suffixes passed _clean_id and the entity name,
minting invisible community/source twins; invisible-only content was
rendered and attested as a provenance source; _clean_id silently
NFKC-folded NFD/fullwidth/padded uuids so the attested provenance id was
not the stored id; and a tainted or malformed first row poisoned
seen_communities, blocking an honest later row for the same community.
"""
from types import SimpleNamespace

import pytest

from layers.l2_semantic import (
    _clean_entity_name,
    _clean_id,
    _render_source,
    get_l2_semantic_context_with_sources,
)

INVISIBLE = ["\ue000", "\ufdd0", "\u2800", "\ufffc", "\u3164", "\u115f", "\uffa0"]


class Driver:
    def __init__(self, records):
        self.records = records

    async def execute_query(self, query, **params):
        return SimpleNamespace(records=self.records)


def _rec(uuid="comm-1", src="src-1", content="owner fact", tainted=False):
    return {
        "uuid": uuid,
        "group_id": "personal",
        "level": 0,
        "members": [
            {
                "uuid": "entity-1",
                "group_id": "personal",
                "tainted": tainted,
                "provenance": [
                    {
                        "uuid": src,
                        "group_id": "personal",
                        "origin_class": "owner",
                        "content": content,
                    }
                ],
            }
        ],
    }


async def _get(records, name="Velan"):
    return await get_l2_semantic_context_with_sources(
        SimpleNamespace(driver=Driver(records)), name
    )


@pytest.mark.parametrize("ch", INVISIBLE)
def test_invisible_id_and_entity_refused(ch):
    assert _clean_id(f"src{ch}1") == ""
    with pytest.raises(ValueError):
        _clean_entity_name(f"Velan{ch}X")


@pytest.mark.parametrize(
    "bad", ["cafe\u0301", "\uff53\uff52\uff431", " src-1 ", "src\u00a01"]
)
def test_clean_id_never_canonicalises(bad):
    # Attested provenance id must be the stored id, byte for byte.
    assert _clean_id(bad) == ""
    assert _clean_id("src-1") == "src-1"
    assert _clean_id("caf\u00e9") == "caf\u00e9"


@pytest.mark.parametrize(
    "bad", ["cafe\u0301", "Velan\u00a0X", "Velan\u3000X", "\uff36elan"]
)
def test_entity_twin_spellings_refused(bad):
    with pytest.raises(ValueError):
        _clean_entity_name(bad)
    assert _clean_entity_name("Velan Trim") == "Velan Trim"


def test_render_strips_invisible_and_invisible_only_is_empty():
    assert _render_source("owner\ue000 fact\u2800hidden\ufffcend") == (
        "owner fact hidden end"
    )
    assert _render_source("\ue000\u2800\ufffc\u3164") == ""


@pytest.mark.asyncio
async def test_tainted_or_malformed_first_row_does_not_poison_community():
    ctx, ids = await _get([_rec(tainted=True), _rec()])
    assert ctx is not None and "owner fact" in ctx
    assert ids == ["comm-1", "src-1"]

    malformed = {"uuid": "comm-1", "group_id": "personal", "level": 0, "members": []}
    ctx, ids = await _get([malformed, _rec()])
    assert ctx is not None and ids == ["comm-1", "src-1"]


@pytest.mark.asyncio
async def test_invisible_source_uuid_and_content_never_attested():
    ctx, ids = await _get([_rec(src="src\ue0001")])
    assert ctx is None and ids == []

    ctx, ids = await _get([_rec(content="\ue000\u2800\ufffc")])
    assert ctx is None and ids == []


@pytest.mark.asyncio
async def test_honest_community_still_renders_once():
    ctx, ids = await _get([_rec(), _rec()])
    assert ctx is not None and ctx.count("owner fact") == 1
    assert ids == ["comm-1", "src-1"]
