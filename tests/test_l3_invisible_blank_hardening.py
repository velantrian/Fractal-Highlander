"""L3 invisible/blank twins (2026-12-15 autonomous pass).

Probed layers/l3_fractal.py (untouched since 12:48, before the invisible
wave): private-use Co / noncharacter Cn / braille-blank / object-replacement
/ Hangul-filler suffixes passed _clean_entity, minting a parallel
l3_profile partition rendering as the real entity, and an invisible-only
entity name was accepted. The getter rendered an invisible-only stored
body as a trusted L3 profile, accepted a blank-glyph provenance_id, and
echoed a blank-glyph created_at header. Invisible-only L2 context and
LLM profile would likewise attest provenance for nothing visible.
"""
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

import layers.l3_fractal as l3

BAD = ["\ue000", "\ufdd0", "\ufffe", "\u2800", "\ufffc", "\u115f",
       "\u034f", "\u17b4", "\ufe0f", "\u0301", "\u3164", "\uffa0"]
TRUST = {"origin_class": "agent_derived", "authoritative_fact": False,
         "provenance_id": "prov-1"}


def test_entity_and_id_invisible_twins_refused():
    for bad in BAD:
        with pytest.raises(ValueError):
            l3._clean_entity("Atlas" + bad)
        with pytest.raises(ValueError):
            l3._clean_entity(bad * 3)
        with pytest.raises(ValueError):
            l3._clean_identifier("u1" + bad, "user_id")
    # Honest bilingual / accented names stay valid.
    assert l3._clean_entity("Велан Atlas") == "Велан Atlas"
    assert l3._clean_entity("café") == "café"
    assert l3._clean_identifier("u-1", "user_id") == "u-1"


def _getter(record, monkeypatch):
    monkeypatch.setattr(l3, "resolve_group_id", lambda kind: "knowledge-group")

    async def execute_query(query, **kwargs):
        return NS(records=[record])

    return NS(driver=NS(execute_query=execute_query))


@pytest.mark.asyncio
async def test_getter_phantom_profile_and_blank_provenance(monkeypatch):
    for record in (
        {"content": "\u2800\ue000", "created_at": "2026-01-01", **TRUST},
        {"content": "\u0301\u0301", "created_at": "2026-01-01", **TRUST},
        {"content": "real", "created_at": "2026-01-01",
         **{**TRUST, "provenance_id": "\u2800"}},
        {"content": "real", "created_at": "2026-01-01",
         **{**TRUST, "provenance_id": "prov\u2800"}},
        {"content": "real", "created_at": "2026-01-01",
         **{**TRUST, "provenance_id": "prov 1"}},
    ):
        out = await l3.get_l3_fractal_context(_getter(record, monkeypatch), "Atlas")
        assert "No L3 profile found" in out
    # Blank-glyph header date degrades to unknown, real profile still reads.
    record = {"content": "профиль", "created_at": "2026\u2800-01-01", **TRUST}
    out = await l3.get_l3_fractal_context(_getter(record, monkeypatch), "Atlas")
    assert "Generated unknown" in out and "профиль" in out


def _world(monkeypatch, *, l2="ctx", profile="профиль"):
    cap = {}
    monkeypatch.setattr(l3, "read_erasure_state", AsyncMock(return_value=(1, None)))
    monkeypatch.setattr(
        l3, "get_l2_semantic_context_with_sources",
        AsyncMock(return_value=(l2, ("s1",))))
    monkeypatch.setattr(l3, "llm_chat_response", AsyncMock(return_value=profile))
    monkeypatch.setattr(l3, "persist_provenance_metadata", AsyncMock())
    monkeypatch.setattr(l3, "resolve_group_id", lambda kind: "knowledge-group")

    async def fake_ingest(graphiti, text, **kwargs):
        cap["profile"] = text
        return {"status": "ok", "completeness": "complete"}

    monkeypatch.setattr(l3, "ingest_text_document", fake_ingest)

    async def execute_query(query, **kwargs):
        if "MENTIONS" in query:
            return NS(records=[{"uuid": kwargs.get("uuid"),
                                "tainted_entities": 0}])
        return NS(records=[{"uuid": "e1"}])

    return NS(driver=NS(execute_query=execute_query)), cap


@pytest.mark.asyncio
async def test_build_invisible_context_and_profile_not_attested(monkeypatch):
    gr, cap = _world(monkeypatch, l2="\u2800\ue000\u0301")
    assert await l3.build_l3_profile(gr, "Atlas", user_id="u1") is None
    assert cap == {}
    l3.llm_chat_response.assert_not_called()

    gr, cap = _world(monkeypatch, profile="\u2800\ue000")
    with pytest.raises(RuntimeError, match="empty profile"):
        await l3.build_l3_profile(gr, "Atlas", user_id="u1")
    assert cap == {}
