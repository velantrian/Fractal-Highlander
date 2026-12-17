"""L3 probe-depth honesty (2026-12-16 autonomous pass).

Probed: get_l3_fractal_context fetched LIMIT 1 (newest) and re-proved
trust in Python, so a newest row failing re-proof — invisible body,
look-alike provenance id, truthy authoritative flag — hid an older
valid profile behind a false "No L3 profile found". Fixed with a
bounded fetch window (51, like L2), skipping untrusted rows, and an
explicit partial answer when the full window holds no trusted row.
Content is substring-bounded in Cypher so the window cannot pull
51 megabyte bodies.
"""
from types import SimpleNamespace as NS

import pytest

import layers.l3_fractal as l3

TRUST = {"origin_class": "agent_derived", "authoritative_fact": False,
         "provenance_id": "prov-1"}
GOOD = {"content": "валидный старый профиль", "created_at": "2026-01-01", **TRUST}


def _getter(rows, monkeypatch, captured=None):
    monkeypatch.setattr(l3, "resolve_group_id", lambda kind: "knowledge-group")

    async def execute_query(query, **kwargs):
        if captured is not None:
            captured["query"] = query
        return NS(records=rows)

    return NS(driver=NS(execute_query=execute_query))


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_newest", [
    {"content": "\u2800\u2800", "created_at": "2026-01-02", **TRUST},
    {"content": "новый", "created_at": "2026-01-02", **TRUST,
     "provenance_id": "prov\u2800x"},
    {"content": "новый", "created_at": "2026-01-02", **TRUST,
     "authoritative_fact": 0},
    {"content": "новый", "created_at": "2026-01-02", **TRUST,
     "origin_class": "owner"},
    {"content": None, "created_at": "2026-01-02", **TRUST},
])
async def test_untrusted_newest_does_not_hide_valid_older(monkeypatch, bad_newest):
    out = await l3.get_l3_fractal_context(
        _getter([bad_newest, GOOD], monkeypatch), "Atlas")
    assert "валидный старый профиль" in out
    assert "No L3 profile found" not in out


@pytest.mark.asyncio
async def test_query_window_and_content_bound(monkeypatch):
    captured = {}
    out = await l3.get_l3_fractal_context(
        _getter([GOOD], monkeypatch, captured), "Atlas")
    assert "валидный старый профиль" in out
    assert f"LIMIT {l3.MAX_L3_FETCH_PROFILES}" in captured["query"]
    assert "substring(coalesce(e.content" in captured["query"]


@pytest.mark.asyncio
async def test_full_window_none_trusted_is_partial_not_absent(monkeypatch):
    bad = {"content": "\u2800", "created_at": "2026-01-02", **TRUST}
    rows = [dict(bad) for _ in range(l3.MAX_L3_FETCH_PROFILES)]
    out = await l3.get_l3_fractal_context(_getter(rows, monkeypatch), "Atlas")
    assert "incomplete" in out
    assert "No L3 profile found" not in out


@pytest.mark.asyncio
async def test_under_window_none_trusted_stays_honest_absence(monkeypatch):
    bad = {"content": "\u2800", "created_at": "2026-01-02", **TRUST}
    out = await l3.get_l3_fractal_context(
        _getter([bad, dict(bad)], monkeypatch), "Atlas")
    assert "No L3 profile found" in out
    out = await l3.get_l3_fractal_context(_getter([], monkeypatch), "Atlas")
    assert "No L3 profile found" in out
