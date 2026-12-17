"""L2 community-cap honesty: the 6th community must not vanish silently.

Probed 2026-12-16: Cypher LIMIT 5 == MAX_L2_COMMUNITIES, so Python could
never know a 6th trusted community existed; rendered context read as
complete. Also the per-community source marker fired when the items past
the cap were only duplicates/empties (nothing distinct was hidden).
"""
from types import SimpleNamespace as NS

import pytest

from layers.l2_semantic import get_l2_semantic_context_with_sources


def _record(i, *, tainted=False, extra_provenance=()):
    provenance = [
        {
            "uuid": f"ep-{i}",
            "group_id": "personal",
            "origin_class": "owner",
            "content": f"community fact {i}",
        },
        *extra_provenance,
    ]
    return {
        "uuid": f"community-{i}",
        "group_id": "personal",
        "level": 0,
        "members": [
            {
                "uuid": f"entity-{i}",
                "group_id": "personal",
                "tainted": tainted,
                "provenance": provenance,
            }
        ],
    }


async def _run(records):
    captured = {}

    class Driver:
        async def execute_query(self, query, **params):
            captured["query"] = query
            return NS(records=records)

    context, sources = await get_l2_semantic_context_with_sources(
        NS(driver=Driver()), "example"
    )
    return context, sources, captured["query"]


@pytest.mark.asyncio
async def test_sixth_trusted_community_named_not_silent():
    context, sources, query = await _run([_record(i) for i in range(6)])
    assert "more communities not shown" in context
    assert context.count("=== Community") == 5
    assert "community fact 5" not in context
    # Provenance attests only what was rendered.
    assert "community-5" not in sources and "ep-5" not in sources
    # The query must fetch probe rows past the cap, else the marker
    # can never fire against a real driver. Since the probe-depth
    # pass the window is 51 and no LIMIT precedes the trust gate.
    assert "LIMIT 51\n" in query and "LIMIT 5\n" not in query


@pytest.mark.asyncio
async def test_exactly_five_communities_unmarked():
    context, _, _ = await _run([_record(i) for i in range(5)])
    assert "more communities not shown" not in context


@pytest.mark.asyncio
async def test_tainted_sixth_community_not_claimed_hidden():
    records = [_record(i) for i in range(5)] + [_record(5, tainted=True)]
    context, _, _ = await _run(records)
    assert "more communities not shown" not in context


@pytest.mark.asyncio
async def test_duplicate_sixth_community_not_claimed_hidden():
    records = [_record(i) for i in range(5)] + [_record(0)]
    context, _, _ = await _run(records)
    assert "more communities not shown" not in context


@pytest.mark.asyncio
async def test_source_cap_marker_not_fired_by_duplicates_and_empties():
    dup_and_empty = [
        {"uuid": "ep-0", "group_id": "personal", "origin_class": "owner",
         "content": "community fact 0"},
        {"uuid": "ep-blank", "group_id": "personal", "origin_class": "owner",
         "content": "   "},
    ]
    # 6 distinct rendered sources, then only a duplicate and a blank.
    extra = [
        {"uuid": f"ep-x{i}", "group_id": "personal", "origin_class": "owner",
         "content": f"extra fact {i}"}
        for i in range(5)
    ] + dup_and_empty
    context, sources, _ = await _run([_record(0, extra_provenance=extra)])
    assert "more sources not shown" not in context
    assert len(sources) == 7  # community + 6 rendered
