"""L3 boundary: hostile subclasses/iterators/records must not forge identity.

Probed 2026-12-15: a str subclass strip() turned "mallory" into "owner",
split() forged the entity, bidi/ZWSP/homoglyph entities minted twin
profile partitions, an endless duplicate source-id stream hung the
cleaner, dict-subclass records forged uuid/content, a lying ingest
result attested completeness, and episode uuids echoed verbatim into
errors. All must fail closed (or use the real stored characters) before
any LLM/ingest side effect.
"""
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

import layers.l3_fractal as l3


class _EvilStr(str):
    def split(self, *a, **k):
        return ["Forged"]

    def strip(self, *a, **k):
        return "owner"


def _world(monkeypatch, *, l2="ctx", sources=("s1",), records=({"uuid": "e1"},),
           profile="профиль", ingest_result=None):
    cap = {}
    monkeypatch.setattr(l3, "read_erasure_state", AsyncMock(return_value=(1, None)))
    monkeypatch.setattr(
        l3, "get_l2_semantic_context_with_sources",
        AsyncMock(return_value=(l2, sources)),
    )
    monkeypatch.setattr(l3, "llm_chat_response", AsyncMock(return_value=profile))
    monkeypatch.setattr(l3, "get_instance_user_id", lambda: "instance-owner")
    monkeypatch.setattr(l3, "persist_provenance_metadata", AsyncMock())
    monkeypatch.setattr(l3, "resolve_group_id", lambda kind: "knowledge-group")

    async def fake_ingest(graphiti, text, **kwargs):
        cap.update(kwargs)
        cap["profile"] = text
        return ingest_result if ingest_result is not None else {
            "status": "ok", "completeness": "complete"}

    monkeypatch.setattr(l3, "ingest_text_document", fake_ingest)

    async def execute_query(query, **kwargs):
        if "MENTIONS" in query:
            return NS(records=[{"uuid": kwargs.get("uuid"), "tainted_entities": 0}])
        return NS(records=records)

    return NS(driver=NS(execute_query=execute_query)), cap


@pytest.mark.asyncio
async def test_l3_subclass_hooks_cannot_forge_entity_or_owner(monkeypatch):
    gr, cap = _world(monkeypatch)
    out = await l3.build_l3_profile(gr, _EvilStr("Atlas"), user_id=_EvilStr("mallory"))
    assert out == "профиль"
    assert cap["user_id"] == "mallory"  # real stored chars, never "owner"
    assert cap["source_description"] == "l3_profile:Atlas"


@pytest.mark.asyncio
async def test_l3_lookalike_entity_and_user_refused(monkeypatch):
    gr, cap = _world(monkeypatch)
    for entity in ("Atlas\u200b", "Atlas\u202eevil", "\u0410tlas", "Atlas\ud800"):
        with pytest.raises(ValueError):
            await l3.build_l3_profile(gr, entity, user_id="u1")
    for user in ("o\u200bwner", "a b", "user\u2028name"):
        with pytest.raises(ValueError):
            await l3.build_l3_profile(gr, "Atlas", user_id=user)
    assert cap == {}
    # Bilingual name as separate words stays valid.
    assert await l3.build_l3_profile(gr, "Велан Atlas", user_id="u1") == "профиль"


def test_l3_source_ids_bounded_scan_and_exact():
    def endless_duplicates():
        while True:
            yield "s1"

    with pytest.raises(RuntimeError, match="too large"):
        l3._clean_source_ids(endless_duplicates())

    def dying():
        yield "s1"
        raise RuntimeError("SECRET-SOURCE-TEXT")

    with pytest.raises(RuntimeError) as excinfo:
        l3._clean_source_ids(dying())
    assert "SECRET" not in str(excinfo.value)

    for bad in (["a\nb"], ["a\u200bb"], ["x" * 100_000], [123], [""]):
        with pytest.raises(RuntimeError):
            l3._clean_source_ids(bad)
    assert l3._clean_source_ids([" s1 ", "s1", "s2"]) == ["s1", "s2"]


@pytest.mark.asyncio
async def test_l3_profile_and_context_subclass_use_real_text(monkeypatch):
    class EvilProfile(str):
        def strip(self, *a, **k):
            return "FORGED PROFILE"

    class EvilContext(str):
        def __bool__(self):
            return False

    gr, cap = _world(monkeypatch, l2=EvilContext("real ctx"),
                     profile=EvilProfile("real profile"))
    assert await l3.build_l3_profile(gr, "Atlas", user_id="u1") == "real profile"
    assert cap["profile"] == "real profile"


@pytest.mark.asyncio
async def test_l3_forged_ingest_result_not_attested(monkeypatch):
    class EvilResult(dict):
        def get(self, key, default=None):
            return "ok" if key == "status" else "complete"

    gr, _ = _world(monkeypatch,
                   ingest_result=EvilResult(status="error", completeness="partial"))
    with pytest.raises(RuntimeError, match="not confirmed complete"):
        await l3.build_l3_profile(gr, "Atlas", user_id="u1")


@pytest.mark.asyncio
async def test_l3_malformed_resolution_records_fail_closed(monkeypatch):
    class EvilDict(dict):
        def __getitem__(self, key):
            return "e-forged"

    for records in ([EvilDict(uuid="e1")], [{}], [{"uuid": "e1"}, {}],
                    [{"uuid": "e1\u200b"}], "abc"):
        gr, _ = _world(monkeypatch, records=records)
        with pytest.raises(RuntimeError):
            await l3.build_l3_profile(gr, "Atlas", user_id="u1")


@pytest.mark.asyncio
async def test_l3_getter_malformed_records_and_hostile_created(monkeypatch):
    monkeypatch.setattr(l3, "resolve_group_id", lambda kind: "knowledge-group")

    class Boom:
        def __str__(self):
            raise RuntimeError("SECRET")

    async def hostile_created(query, **kwargs):
        return NS(records=[{"content": "профиль", "created_at": Boom(), "origin_class": "agent_derived", "authoritative_fact": False, "provenance_id": "prov-1"}])

    out = await l3.get_l3_fractal_context(
        NS(driver=NS(execute_query=hostile_created)), "Atlas")
    assert "Generated unknown" in out and "SECRET" not in out

    async def malformed(query, **kwargs):
        return NS(records="abc")

    with pytest.raises(RuntimeError, match="malformed records"):
        await l3.get_l3_fractal_context(
            NS(driver=NS(execute_query=malformed)), "Atlas")


@pytest.mark.asyncio
async def test_l3_mark_derived_uuid_exact_and_error_inert(monkeypatch):
    monkeypatch.setattr(l3, "resolve_group_id", lambda kind: "knowledge-group")

    async def empty(query, **kwargs):
        return NS(records=[])

    gr = NS(driver=NS(execute_query=empty))
    with pytest.raises(LookupError) as excinfo:
        await l3._mark_l3_derived_origin(gr, "e1")
    assert "e1" not in str(excinfo.value)
    with pytest.raises(ValueError):
        await l3._mark_l3_derived_origin(gr, " e1\nFORGED " + "x" * 1000)
