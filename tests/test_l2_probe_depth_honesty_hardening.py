"""L2 probe-depth honesty: untrusted rows must not hide trusted ones.

Probed 2026-12-16: the Cypher had ``LIMIT 6`` on distinct communities
*before* the trust gate, so six untrusted communities could crowd out
every trusted one behind them, and the final ``LIMIT 6`` left only one
probe row past the render cap -- a tainted 6th row made a trusted 7th
invisible while the context read as complete. The Python scan also
broke silently at 50 records.
"""
from types import SimpleNamespace as NS

import pytest

from layers.l2_semantic import get_l2_semantic_context_with_sources


def _record(i, *, tainted=False):
    return {
        "uuid": f"community-{i}",
        "group_id": "personal",
        "level": 0,
        "members": [
            {
                "uuid": f"entity-{i}",
                "group_id": "personal",
                "tainted": tainted,
                "provenance": [
                    {
                        "uuid": f"ep-{i}",
                        "group_id": "personal",
                        "origin_class": "owner",
                        "content": f"community fact {i}",
                    }
                ],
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
async def test_trust_gate_runs_before_any_limit():
    _, _, query = await _run([_record(0)])
    # No LIMIT may precede the all(...) trust gate: a pre-gate limit
    # lets untrusted communities crowd trusted ones out of the fetch.
    gate = query.index("WHERE all(member IN members")
    assert "LIMIT" not in query[:gate]
    # The post-gate fetch must probe well past the render cap (5), so
    # rows Python re-rejects cannot hide a trusted community behind
    # a single probe row.
    tail = query[gate:]
    assert "LIMIT 51" in tail


@pytest.mark.asyncio
async def test_tainted_rows_before_trusted_do_not_hide_it():
    records = [_record(i, tainted=True) for i in range(6)] + [_record(6)]
    context, sources, _ = await _run(records)
    assert "community fact 6" in context
    assert "community-6" in sources and "ep-6" in sources
    assert "more communities" not in context


@pytest.mark.asyncio
async def test_tainted_sixth_then_trusted_seventh_named_capped():
    records = (
        [_record(i) for i in range(5)]
        + [_record(5, tainted=True), _record(6)]
    )
    context, sources, _ = await _run(records)
    assert context.count("=== Community") == 5
    assert "more communities not shown" in context
    assert "community-6" not in sources


@pytest.mark.asyncio
async def test_full_fetch_window_marks_possible_more():
    # 51 rows fill the fetch window: the query may have truncated
    # further communities, so even with only 3 rendered the context
    # must not read as complete.
    records = [_record(i, tainted=True) for i in range(48)] + [
        _record(i) for i in range(48, 51)
    ]
    context, _, _ = await _run(records)
    assert context.count("=== Community") == 3
    assert "may exist" in context


@pytest.mark.asyncio
async def test_full_window_all_untrusted_is_partial_not_absent():
    records = [_record(i, tainted=True) for i in range(51)]
    context, sources, _ = await _run(records)
    # Trusted communities may sit past the window: say partial,
    # never silently return absence (None).
    assert context is not None and "may exist" in context
    assert sources == []


@pytest.mark.asyncio
async def test_under_window_all_untrusted_stays_absent():
    records = [_record(i, tainted=True) for i in range(6)]
    context, sources, _ = await _run(records)
    assert context is None and sources == []
