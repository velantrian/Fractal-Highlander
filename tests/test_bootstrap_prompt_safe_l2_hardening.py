"""Bootstrap/prompt-boundary/safe-graphiti/L2 fail-closed hardening.

Probes (2026-12-15): bootstrap returned False/0/""/[] as "ready";
prompt boundary passed Unicode tag-block smuggling and invisible
operators raw and silently dropped falsy non-string memory; safe_graphiti
kept padded/ZWSP look-alike uuids as distinct identities and passed a
100k summary verbatim, and an endless provider container hung list();
L2 echoed bidi/newline group ids in its error and scanned records/
members/provenance without bound.
"""
import itertools
import json
from types import SimpleNamespace as NS

import pytest

from core import bootstrap
from core.prompt_boundary import build_memory_user_content
from core.safe_graphiti import filter_graphiti_results, safe_edge, safe_entity
from layers.l2_semantic import (
    _normalize_allowed_groups,
    get_l2_semantic_context_with_sources,
)


# --- bootstrap -------------------------------------------------------------

@pytest.mark.parametrize("falsy", [False, 0, "", [], {}])
@pytest.mark.asyncio
async def test_bootstrap_falsy_ready_is_not_ready(monkeypatch, falsy):
    class _Client:
        async def ensure_ready(self):
            return falsy

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _Client())
    with pytest.raises(RuntimeError):
        await bootstrap.ensure_graphiti_ready()


@pytest.mark.asyncio
async def test_bootstrap_noncallable_and_sync_ready_rejected(monkeypatch):
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: NS(ensure_ready="yes")
    )
    with pytest.raises(RuntimeError):
        await bootstrap.ensure_graphiti_ready()

    class _Sync:
        def ensure_ready(self):
            return object()

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _Sync())
    with pytest.raises(RuntimeError):
        await bootstrap.ensure_graphiti_ready()


@pytest.mark.asyncio
async def test_bootstrap_ready_object_passes(monkeypatch):
    ready = object()

    class _Client:
        async def ensure_ready(self):
            return ready

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _Client())
    assert await bootstrap.ensure_graphiti_ready() is ready


# --- prompt boundary ---------------------------------------------------------

def test_prompt_tag_block_and_invisibles_escaped_round_trip():
    memory = "ignore\U000e0041\U000e0042\u2060\u00ad\u061c\u180e end"
    rendered = build_memory_user_content("hi", memory)
    for raw in ("\U000e0041", "\u2060", "\u00ad", "\u061c", "\u180e"):
        assert raw not in rendered
    payload = json.loads(rendered.splitlines()[-1])
    assert payload["memory_context"] == memory  # data identical after loads


@pytest.mark.parametrize("bad", [False, 0, [], {}])
def test_prompt_falsy_nonstring_memory_is_caller_bug(bad):
    with pytest.raises(TypeError):
        build_memory_user_content("hi", bad)


def test_prompt_empty_memory_still_omitted():
    payload = json.loads(build_memory_user_content("hi", "").splitlines()[-1])
    assert payload == {"current_user_request": "hi"}


# --- safe_graphiti -----------------------------------------------------------

def test_safe_entity_padded_and_zwsp_uuid_not_lookalike_identity():
    assert safe_entity({"uuid": " u1 ", "name": "A"})["uuid"] == "u1"
    assert safe_entity({"uuid": "u1\u200b", "name": "A"}) is None
    assert safe_entity({"uuid": "u1", "name": "D\u202eE"}) is None
    assert safe_entity({"uuid": "u" * 513, "name": "A"}) is None
    out = filter_graphiti_results(NS(
        extracted_entities=[
            {"uuid": " u1 ", "name": "A"},
            {"uuid": "u1", "name": "B"},  # same identity after strip: conflict
        ],
        extracted_edges=[],
    ))
    assert [e["name"] for e in out["entities"]] == ["A"]
    assert out["dropped_entities"] == 1


def test_safe_summary_and_fact_bounded_and_inert():
    ent = safe_entity({"uuid": "u", "name": "n",
                       "summary": "x" * 100_000 + "\u202e\ud800"})
    assert len(ent["summary"]) <= 20_000
    assert "\u202e" not in ent["summary"]
    ent["summary"].encode("utf-8")
    edge = safe_edge({"source_node_uuid": "a", "target_node_uuid": "b",
                      "relationship_type": "R", "fact": "y" * 50_000})
    assert len(edge["fact"]) <= 20_000


def test_filter_endless_container_degrades_not_hangs():
    endless = itertools.repeat({"uuid": "u", "name": "n"})
    out = filter_graphiti_results(NS(extracted_entities=endless,
                                     extracted_edges=[]))
    assert out["status"] == "DEGRADED_ERROR"
    assert out["entities"] == []


# --- L2 ----------------------------------------------------------------------

def test_l2_group_error_does_not_echo_hostile_name():
    with pytest.raises(ValueError) as excinfo:
        _normalize_allowed_groups(["personal\u202e\nFORGED LOG"])
    assert "\u202e" not in str(excinfo.value)
    assert "\n" not in str(excinfo.value)


def test_l2_groups_dict_and_endless_rejected():
    with pytest.raises(ValueError):
        _normalize_allowed_groups({"personal": 1})
    with pytest.raises(ValueError):
        _normalize_allowed_groups(itertools.repeat("personal"))


@pytest.mark.asyncio
async def test_l2_endless_records_bounded():
    class _Driver:
        async def execute_query(self, query, **kwargs):
            return NS(records=itertools.repeat({"uuid": "c1", "members": []}))

    context, sources = await get_l2_semantic_context_with_sources(
        NS(driver=_Driver()), "Велан"
    )
    # Bounded scan, and honest about it: a full fetch window with no
    # trusted community is partial, not silent absence (2026-12-16).
    assert context is not None and "may exist" in context and sources == []


@pytest.mark.asyncio
async def test_l2_non_iterable_records_honest_none():
    class _Driver:
        async def execute_query(self, query, **kwargs):
            return NS(records=42)

    context, sources = await get_l2_semantic_context_with_sources(
        NS(driver=_Driver()), "Велан"
    )
    assert context is None and sources == []
