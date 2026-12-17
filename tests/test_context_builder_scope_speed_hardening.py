"""Context-builder scope/speed hardening (invented data only).

Foreign/expired/duplicate hits must not starve valid facts out of a
small context, a missing group_id is not canonical, corrupt deleted /
quarantine flags fail closed, future valid_at is not current,
source_description is provenance not identity, and a huge stored
summary must not cost seconds to render 240 chars.
"""
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from queries.context_builder import _one_line, build_agent_context


def _graphiti(edges, records):
    async def execute_query(query, **kwargs):
        return NS(records=records)

    return NS(
        search_=AsyncMock(return_value=NS(edges=edges)),
        driver=NS(execute_query=execute_query),
    )


def _edge(src="a", tgt="b", rel="KNOWS", **kw):
    base = dict(group_id="personal", deleted=False, erasure_quarantined=False,
                erasure_quarantine=None, invalid_at=None, expired_at=None,
                valid_at=None)
    base.update(kw)
    return NS(source_node_uuid=src, target_node_uuid=tgt, relationship_type=rel, **base)


def _rec(uuid, name="Node", **kw):
    row = {
        "uuid": uuid,
        "labels": ["Entity"],
        "name": name,
        "summary": None,
        "content": None,
        "episode_body": None,
        "source_description": None,
        "deleted": False,
        "erasure_quarantined": False,
        "erasure_quarantine": None,
        "group_id": "personal",
    }
    row.update(kw)
    return row


@pytest.mark.asyncio
async def test_foreign_hits_do_not_starve_valid_fact_from_minimal_context():
    edges = [_edge(f"x{i}", f"y{i}", group_id="evil") for i in range(5)]
    edges += [_edge("a", "b"), _edge("a", "b")]  # duplicate must not eat a slot
    out = await build_agent_context(
        _graphiti(edges, [_rec("a", "Alice"), _rec("b", "Bob")]),
        "Alice",
        context_size="minimal",
    )
    assert out is not None and "Alice KNOWS Bob" in out
    assert out.count("Alice KNOWS Bob") == 1


@pytest.mark.asyncio
async def test_missing_group_id_is_not_canonical():
    assert (
        await build_agent_context(
            _graphiti([_edge(group_id=None)], [_rec("a", "Alice"), _rec("b", "Bob")]),
            "Alice",
        )
        is None
    )
    assert (
        await build_agent_context(
            _graphiti(
                [_edge()],
                [_rec("a", "Alice", group_id=None), _rec("b", "Bob")],
            ),
            "Alice",
        )
        is None
    )


@pytest.mark.asyncio
async def test_corrupt_deleted_and_quarantine_flags_fail_closed():
    for edge_kw, rec_kw in (
        ({"deleted": 1}, {}),
        ({"erasure_quarantine": "evt-1"}, {}),
        ({"erasure_quarantined": "yes"}, {}),
        ({}, {"deleted": 1}),
        ({}, {"erasure_quarantine": "evt-1"}),
        ({}, {"deleted": "evt-1"}),
    ):
        out = await build_agent_context(
            _graphiti([_edge(**edge_kw)], [_rec("a", "Alice", **rec_kw), _rec("b", "Bob")]),
            "Alice",
        )
        assert out is None, (edge_kw, rec_kw)
    # Clearly-false flags still render.
    out = await build_agent_context(
        _graphiti(
            [_edge(deleted=0, erasure_quarantine=[])],
            [_rec("a", "Alice", deleted="false"), _rec("b", "Bob")],
        ),
        "Alice",
    )
    assert out is not None and "Alice KNOWS Bob" in out


@pytest.mark.asyncio
async def test_future_or_garbage_valid_at_is_not_current():
    future = datetime.now(timezone.utc) + timedelta(days=365)
    for valid_at in (future, future.isoformat(), "not-a-date", 12345):
        out = await build_agent_context(
            _graphiti([_edge(valid_at=valid_at)], [_rec("a", "Alice"), _rec("b", "Bob")]),
            "Alice",
        )
        assert out is None, valid_at
    past = datetime.now(timezone.utc) - timedelta(days=30)
    out = await build_agent_context(
        _graphiti([_edge(valid_at=past)], [_rec("a", "Alice"), _rec("b", "Bob")]),
        "Alice",
    )
    assert out is not None and "Alice KNOWS Bob" in out


@pytest.mark.asyncio
async def test_source_description_is_not_node_identity():
    out = await build_agent_context(
        _graphiti(
            [_edge()],
            [
                _rec("a", name=None, source_description="imported from untrusted dump"),
                _rec("b", "Bob"),
            ],
        ),
        "Alice",
    )
    assert out is None or "untrusted dump" not in out


def test_huge_text_scan_is_bounded():
    big = "word " * 4_000_000  # 20M chars
    start = time.perf_counter()
    out = _one_line(big, 240)
    elapsed = time.perf_counter() - start
    assert out is not None and len(out) <= 243
    assert elapsed < 0.5, elapsed
    # Text hiding behind a huge invisible prefix is honestly dropped,
    # not scanned whole.
    assert _one_line(" " * 1_000_000 + "Alice", 240) is None


@pytest.mark.asyncio
async def test_overlong_entity_refused_before_search():
    graphiti = _graphiti([_edge()], [_rec("a", "Alice"), _rec("b", "Bob")])
    assert await build_agent_context(graphiti, "x" * 20_000) is None
    graphiti.search_.assert_not_awaited()
