"""L2/L3 provenance ids: pure-script visual twins are one id, not two.

_clean_id/_clean_identifier refuse mixed-script ids, but pure-script
twins passed and casefold dedupe keys attested both spellings: an
all-Cyrillic "асе" beside Latin "ace" (likewise log1/logl, O0/00)
rendered as two communities / two independent owner sources in L2 and
as two independent L2 sources in L3 provenance (probed 2026-12-16,
HOLES=24). Dedupe keys now use the same skeleton registries as
Observer/access_gate/provenance_persistence; ids stay verbatim, first
wins, a singleton twin-shaped id stays valid, and honest distinct ids
(S/5, rn/m, pure Cyrillic words) stay distinct.
"""
from types import SimpleNamespace

import pytest

from layers.l2_semantic import get_l2_semantic_context_with_sources
from layers.l3_fractal import _clean_source_ids

TWIN_PAIRS = [
    ("ace", "асе"), ("log1", "logl"), ("O0", "00"), ("l1", "I1"),
    ("e1", "е1"), ("Ox", "Ох"), ("data_o", "data_0"), ("B1", "В1"),
    ("ACE", "ᎪᏟᎬ"), ("hou", "հօս"),
]
DISTINCT_PAIRS = [
    ("s5", "55"), ("burn", "bum"), ("задача", "task"), ("ep-1", "ep-2"),
]


class Driver:
    def __init__(self, records):
        self.records = records

    async def execute_query(self, query, **params):
        return SimpleNamespace(records=self.records)


def _rec(uuid, sources):
    return {
        "uuid": uuid, "group_id": "personal", "level": 0,
        "members": [{
            "uuid": "entity-1", "group_id": "personal", "tainted": False,
            "provenance": [
                {"uuid": u, "group_id": "personal",
                 "origin_class": "owner", "content": c}
                for u, c in sources
            ],
        }],
    }


async def _l2(records):
    return await get_l2_semantic_context_with_sources(
        SimpleNamespace(driver=Driver(records)), "example")


@pytest.mark.asyncio
@pytest.mark.parametrize("a,b", TWIN_PAIRS)
async def test_l2_twin_sources_count_once(a, b):
    context, ids = await _l2([_rec("comm-1", [(a, "first"), (b, "second")])])
    assert ids == ["comm-1", a]
    assert "second" not in context


@pytest.mark.asyncio
@pytest.mark.parametrize("a,b", TWIN_PAIRS)
async def test_l2_twin_communities_count_once(a, b):
    context, ids = await _l2([_rec(a, [("s1", "one")]), _rec(b, [("s2", "two")])])
    assert ids == [a, "s1"]
    assert "two" not in context


@pytest.mark.asyncio
async def test_l2_community_source_twin_not_both_attested():
    # Provenance is one flat id list: a source twin of its own community
    # (or of an earlier attested source's community twin) must not add a
    # second id rendering as the first.
    _, ids = await _l2([_rec("ace", [("асе", "x"), ("real-1", "y")])])
    assert ids == ["ace", "real-1"]
    _, ids = await _l2([_rec("comm-1", [("ace", "x")]), _rec("асе", [("s2", "y")])])
    assert ids == ["comm-1", "ace"]


@pytest.mark.parametrize("a,b", TWIN_PAIRS)
def test_l3_twin_source_ids_count_once(a, b):
    assert _clean_source_ids([a, b]) == [a]
    assert _clean_source_ids([b, a]) == [b]


@pytest.mark.parametrize("a,b", DISTINCT_PAIRS)
def test_distinct_ids_stay_distinct(a, b):
    assert _clean_source_ids([a, b]) == [a, b]


@pytest.mark.asyncio
async def test_singleton_twin_shaped_id_stays_valid_verbatim():
    context, ids = await _l2([_rec("асе", [("logl", "evidence")])])
    assert ids == ["асе", "logl"]
    assert "evidence" in context
    assert _clean_source_ids(["асе"]) == ["асе"]
