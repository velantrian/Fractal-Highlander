"""ORDER BY tie-break determinism (2026-12-16 autonomous pass).

Probed: four bounded/ordered reads sorted by timestamp alone, so rows
sharing a created_at/valid_at came back in arbitrary driver order —
L3 could attest either of two same-instant profiles, the previous-
episode and erasure-exposure LIMIT windows could include either of
two same-instant episodes, and the provenance migration plan order
was unstable between runs. Fixed by adding the episode uuid as a
deterministic secondary key in every one of those queries (L2 and
settlement already did this).
"""
import asyncio
from types import SimpleNamespace as NS

import pytest

import core.erasure_guard as guard
import core.erasure_scope as scope
import core.provenance_migration as prov
import layers.l3_fractal as l3


def _norm(query):
    return " ".join(query.split())


@pytest.mark.asyncio
async def test_l3_query_tiebreaks_on_uuid(monkeypatch):
    monkeypatch.setattr(l3, "resolve_group_id", lambda kind: "knowledge-group")
    captured = {}

    async def execute_query(query, **kwargs):
        captured["query"] = query
        return NS(records=[])

    graphiti = NS(driver=NS(execute_query=execute_query))
    await l3.get_l3_fractal_context(graphiti, "Atlas")
    assert "ORDER BY coalesce(e.created_at, e.valid_at) DESC, e.uuid DESC" in _norm(
        captured["query"])


def test_provenance_scan_query_tiebreaks_on_uuid():
    captured = {}

    async def execute_query(query, **kwargs):
        captured["query"] = query
        return NS(records=[])

    graphiti = NS(driver=NS(execute_query=execute_query))
    assert asyncio.run(prov.scan_legacy_derived(graphiti)) == []
    assert "ORDER BY coalesce(e.created_at,e.valid_at) ASC, e.uuid ASC" in _norm(
        captured["query"])


@pytest.mark.asyncio
async def test_previous_episode_window_tiebreaks_on_uuid():
    queries = []

    async def execute_query(query, **kwargs):
        queries.append(query)
        if len(queries) == 1:
            return NS(records=[{"n": 1}])
        return NS(records=[{"uuid": "ep-b"}, {"uuid": "ep-a"}])

    graphiti = NS(driver=NS(execute_query=execute_query))
    out = await guard.live_previous_episode_uuids(graphiti, "group-1", None, limit=2)
    assert out == ["ep-a", "ep-b"]
    assert "ORDER BY e.valid_at DESC, e.uuid DESC" in _norm(queries[1])


@pytest.mark.asyncio
async def test_erasure_exposure_window_tiebreaks_on_uuid(monkeypatch):
    queries = []

    async def fake_rows(graphiti, cypher, **params):
        queries.append(cypher)
        return []

    monkeypatch.setattr(scope, "_rows", fake_rows)
    seed = scope.Seed("target-1", "group-1", "2026-01-01T00:00:00+00:00", [], [])
    await scope.compute_area(NS(), seed)
    assert any(
        "ORDER BY e.valid_at ASC, e.uuid ASC" in _norm(q) for q in queries)
