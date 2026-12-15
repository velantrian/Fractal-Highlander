"""Residual boundary holes in core/erasure_guard.py (2026-12-15 pass).

Confirmed by probe before the fix: source_claim="false" enabled excluding
one's own claim from the recall hold by truthiness; a 5M-char group
expression was interpolated into Cypher; a padded uuid was stripped and
erased the victim (a padded event_id was attested stripped); a 10**5000
revision was accepted and passed to the driver; lone surrogates in
_raw_text reached the driver encode; a garbage reference_time string was
passed verbatim; internal NBSP, variation selectors, mixed-script
homoglyphs and NFD twins were accepted as identities.
"""
import asyncio

import pytest

from core import erasure_guard as eg


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    async def execute_query(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return self.handler(query, kwargs)


class _Graphiti:
    def __init__(self, handler):
        self.driver = _Driver(handler)


def test_source_claim_must_be_exact_bool():
    for bad in ("false", 1, object(), None):
        with pytest.raises(ValueError):
            eg.blocked_node("n", source_claim=bad)
        with pytest.raises(ValueError):
            eg.recall_group_hold("$g", source_claim=bad)
    assert "$source_claim_token" in eg.blocked_node("n", source_claim=True)
    assert "$source_claim_token" not in eg.blocked_node("n", source_claim=False)


def test_group_expression_length_capped():
    with pytest.raises(ValueError):
        eg.recall_group_hold("$" + "a" * 5_000_000)
    with pytest.raises(ValueError):
        eg.recall_group_hold("a" * 5_000_000 + ".group_id")
    assert "fz_rc.group_id = $group_id" in eg.recall_group_hold("$group_id")
    assert "fz_rc.group_id = n.group_id" in eg.recall_group_hold("n.group_id")
    assert "fz_rc.group_id = @N.group_id" in eg.recall_group_hold("@N.group_id")


def test_padded_identity_refused_not_retargeted():
    def handler(query, kwargs):
        return _Res([])

    graphiti = _Graphiti(handler)
    with pytest.raises(ValueError):
        asyncio.run(eg.erase_node(graphiti, uuid="  victim-uuid\n"))
    assert graphiti.driver.calls == []  # nothing reached the driver
    with pytest.raises(RuntimeError):
        eg._event_fields({"event_id": "  ev-9 ", "event_revision": 1,
                          "database_revision": 1, "event_mode": "soft",
                          "event_status": "SCOPED"})


def test_lookalike_identities_refused_pure_scripts_kept():
    for bad in ("ab\u00a0cd", "abc\ufe0fdef", "\u0430cct-1", "cafe\u0301-1"):
        with pytest.raises(ValueError):
            eg._clean_id(bad, "uuid")
    assert eg._clean_id("группа-один", "group_id") == "группа-один"
    assert eg._clean_id("group one", "group_id") == "group one"
    # NFC but mixed ASCII + non-ASCII letters: refused like homoglyphs.
    with pytest.raises(ValueError):
        eg._clean_id("caf\u00e9-1", "uuid")


def test_huge_revision_refused_everywhere():
    huge = 10 ** 5000
    graphiti = _Graphiti(lambda q, kw: _Res([{"revision": huge, "open": False}]))
    with pytest.raises(RuntimeError):
        asyncio.run(eg.read_erasure_state(graphiti))
    graphiti = _Graphiti(lambda q, kw: _Res([{"n": 0}]))
    with pytest.raises(ValueError):
        asyncio.run(eg.require_erasure_revision(graphiti, huge, group_id="grp"))
    assert graphiti.driver.calls == []
    with pytest.raises(RuntimeError):
        eg._event_fields({"event_id": "ev-1", "event_revision": huge,
                          "database_revision": 1, "event_mode": "soft",
                          "event_status": "SCOPED"})
    ok = _Graphiti(lambda q, kw: _Res([{"revision": 7, "open": True}]))
    assert asyncio.run(eg.read_erasure_state(ok)) == (7, True)


def test_raw_text_lone_surrogate_excludes_candidate():
    graphiti = _Graphiti(lambda q, kw: _Res([]))
    admitted = asyncio.run(eg.admit_search_candidates(graphiti, [
        {"type": "episode", "uuid": "u-1", "group_id": "grp",
         "_raw_text": ["bad\ud800text", ""]}]))
    assert admitted == set()
    assert graphiti.driver.calls == []  # never reached the driver encode


def test_reference_time_garbage_refused_before_driver():
    graphiti = _Graphiti(lambda q, kw: _Res([{"n": 1}]))
    with pytest.raises(ValueError):
        asyncio.run(eg.live_previous_episode_uuids(
            graphiti, "grp", "not-a-date\nFORGED"))
    assert graphiti.driver.calls == []
    # Honest ISO still flows.
    calls = {"n": 0}

    def handler(query, kwargs):
        calls["n"] += 1
        return _Res([{"n": 1}]) if calls["n"] == 1 else _Res([])

    graphiti = _Graphiti(handler)
    assert asyncio.run(eg.live_previous_episode_uuids(
        graphiti, "grp", "2026-12-15T10:00:00+01:00")) == []
