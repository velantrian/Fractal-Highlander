"""L3 hostile-__class__ isinstance hardening (2026-12-17).

Before the fix isinstance consulted __class__: a hostile property
raising KeyboardInterrupt/SystemExit escaped the identity cleaners,
source-id provenance, driver records, L2 context, raw profile and
stored content/created_at verbatim with its secret; a spoofed
__class__=str/list crashed the unbound base reads with raw TypeError;
a real tuple lying __class__=list lost its honest source ids/records;
and an honest frozenset of source ids was always refused because
set.__iter__ does not accept frozenset (probe HOLES=61/80 -> 0/80).
Classification is now by real type (_real_isinstance, mirror of
core.context_guard); honest subclasses still pass and read via the
base class, spoofs attest nothing, hostile iterators/records property
fail closed whole.
"""
from datetime import datetime
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

import layers.l3_fractal as l3

SECRET = "SECRET-L3-HOSTILE"
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


def _raising(exc_type):
    class R:
        @property
        def __class__(self):
            raise exc_type(SECRET)
    return R()


def _spoof(real_cls):
    class S:
        @property
        def __class__(self):
            return real_cls
    return S()


class LyingStr(str):
    @property
    def __class__(self):
        return int


class LyingList(list):
    @property
    def __class__(self):
        return tuple


class LyingTuple(tuple):
    @property
    def __class__(self):
        return list


class LyingSet(set):
    @property
    def __class__(self):
        return frozenset


@pytest.mark.parametrize("exc", EXCS)
def test_raising_class_identity_cleaners_fail_clean(exc):
    for fn in (lambda v: l3._clean_identifier(v, "field"),
               l3._clean_entity, l3._clean_user):
        with pytest.raises(ValueError) as excinfo:
            fn(_raising(exc))
        assert SECRET not in str(excinfo.value)


def test_spoof_str_identity_refused_lying_str_honest():
    with pytest.raises(ValueError):
        l3._clean_identifier(_spoof(str), "field")
    with pytest.raises(ValueError):
        l3._clean_entity(_spoof(str))
    assert l3._clean_identifier(LyingStr("u1"), "field") == "u1"
    assert l3._clean_entity(LyingStr("Atlas")) == "Atlas"


@pytest.mark.parametrize("exc", EXCS)
def test_raising_class_source_ids_fail_clean(exc):
    with pytest.raises(RuntimeError) as excinfo:
        l3._clean_source_ids(_raising(exc))
    assert SECRET not in str(excinfo.value)
    with pytest.raises(RuntimeError) as excinfo:
        l3._clean_source_ids([_raising(exc)])
    assert SECRET not in str(excinfo.value)


@pytest.mark.parametrize("cls", [str, bytes, dict, list, tuple, set, frozenset])
def test_spoof_container_source_ids_refused(cls):
    with pytest.raises(RuntimeError):
        l3._clean_source_ids(_spoof(cls))


def test_source_ids_lying_containers_and_frozenset_honest():
    assert l3._clean_source_ids(LyingList(["s1", "s2"])) == ["s1", "s2"]
    assert l3._clean_source_ids(LyingTuple(("s1",))) == ["s1"]
    assert l3._clean_source_ids(LyingSet({"s1"})) == ["s1"]
    assert l3._clean_source_ids(frozenset({"s1"})) == ["s1"]
    assert l3._clean_source_ids([LyingStr("s1")]) == ["s1"]
    with pytest.raises(RuntimeError):
        l3._clean_source_ids([_spoof(str)])


@pytest.mark.parametrize("exc", EXCS)
def test_dying_source_id_iterator_fails_clean(exc):
    def dying():
        yield "s1"
        raise exc(SECRET)

    with pytest.raises(RuntimeError) as excinfo:
        l3._clean_source_ids(dying())
    assert SECRET not in str(excinfo.value)


def test_hostile_source_id_iter_fails_clean():
    class HostileIter:
        def __iter__(self):
            raise KeyboardInterrupt(SECRET)

    with pytest.raises(RuntimeError) as excinfo:
        l3._clean_source_ids(HostileIter())
    assert SECRET not in str(excinfo.value)


@pytest.mark.parametrize("exc", EXCS)
def test_raising_class_records_fail_clean(exc):
    with pytest.raises(RuntimeError) as excinfo:
        l3._exact_records(NS(records=_raising(exc)))
    assert SECRET not in str(excinfo.value)


@pytest.mark.parametrize("cls", [list, tuple, str, dict])
def test_spoof_records_refused(cls):
    with pytest.raises(RuntimeError):
        l3._exact_records(NS(records=_spoof(cls)))


def test_records_lying_containers_honest_and_hostile_property():
    assert l3._exact_records(
        NS(records=LyingList([{"uuid": "e1"}]))) == [{"uuid": "e1"}]
    assert l3._exact_records(
        NS(records=LyingTuple(({"uuid": "e1"},)))) == [{"uuid": "e1"}]

    class HostileRecordsProp:
        @property
        def records(self):
            raise KeyboardInterrupt(SECRET)

    with pytest.raises(RuntimeError) as excinfo:
        l3._exact_records(HostileRecordsProp())
    assert SECRET not in str(excinfo.value)


def _world(monkeypatch, *, l2="ctx", sources=("s1",), profile="профиль"):
    monkeypatch.setattr(l3, "read_erasure_state",
                        AsyncMock(return_value=(1, None)))
    monkeypatch.setattr(l3, "get_l2_semantic_context_with_sources",
                        AsyncMock(return_value=(l2, sources)))
    monkeypatch.setattr(l3, "llm_chat_response",
                        AsyncMock(return_value=profile))
    monkeypatch.setattr(l3, "get_instance_user_id", lambda: "instance-owner")
    monkeypatch.setattr(l3, "persist_provenance_metadata", AsyncMock())
    monkeypatch.setattr(l3, "resolve_group_id", lambda kind: "knowledge-group")

    async def fake_ingest(graphiti, text, **kwargs):
        return {"status": "ok", "completeness": "complete"}

    monkeypatch.setattr(l3, "ingest_text_document", fake_ingest)

    async def execute_query(query, **kwargs):
        if "MENTIONS" in query:
            return NS(records=[{"uuid": kwargs.get("uuid"),
                                "tainted_entities": 0}])
        return NS(records=[{"uuid": "e1"}])

    return NS(driver=NS(execute_query=execute_query))


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_build_raising_class_surfaces_fail_clean(monkeypatch, exc):
    gr = _world(monkeypatch)
    with pytest.raises(ValueError) as excinfo:
        await l3.build_l3_profile(gr, _raising(exc), user_id="u1")
    assert SECRET not in str(excinfo.value)
    with pytest.raises(ValueError):
        await l3.build_l3_profile(gr, "Atlas", user_id=_raising(exc))
    with pytest.raises(ValueError):
        await l3._mark_l3_derived_origin(gr, _raising(exc))
    for kwargs in ({"l2": _raising(exc)}, {"sources": _raising(exc)},
                   {"profile": _raising(exc)}):
        gr = _world(monkeypatch, **kwargs)
        with pytest.raises(RuntimeError) as excinfo:
            await l3.build_l3_profile(gr, "Atlas", user_id="u1")
        assert SECRET not in str(excinfo.value)


@pytest.mark.asyncio
async def test_build_spoof_str_refused_lying_str_honest(monkeypatch):
    gr = _world(monkeypatch, l2=_spoof(str))
    with pytest.raises(RuntimeError):
        await l3.build_l3_profile(gr, "Atlas", user_id="u1")
    gr = _world(monkeypatch, profile=_spoof(str))
    with pytest.raises(RuntimeError):
        await l3.build_l3_profile(gr, "Atlas", user_id="u1")
    gr = _world(monkeypatch, l2=LyingStr("real ctx"),
                profile=LyingStr("real profile"))
    assert await l3.build_l3_profile(
        gr, "Atlas", user_id="u1") == "real profile"


def _getter(monkeypatch, content, created):
    monkeypatch.setattr(l3, "resolve_group_id", lambda kind: "knowledge-group")

    async def execute_query(query, **kwargs):
        return NS(records=[{
            "content": content, "created_at": created,
            "origin_class": "agent_derived", "authoritative_fact": False,
            "provenance_id": "prov-1"}])

    return NS(driver=NS(execute_query=execute_query))


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", EXCS)
async def test_get_raising_class_content_created_fail_clean(monkeypatch, exc):
    gr = _getter(monkeypatch, _raising(exc), "2026-12-17")
    out = await l3.get_l3_fractal_context(gr, "Atlas")
    assert "No L3 profile found" in out and SECRET not in out
    gr = _getter(monkeypatch, "профиль", _raising(exc))
    out = await l3.get_l3_fractal_context(gr, "Atlas")
    assert "Generated unknown" in out and SECRET not in out
    with pytest.raises(ValueError):
        await l3.get_l3_fractal_context(gr, _raising(exc))


@pytest.mark.asyncio
async def test_get_spoof_refused_lying_str_honest(monkeypatch):
    gr = _getter(monkeypatch, _spoof(str), "2026-12-17")
    assert "No L3 profile found" in await l3.get_l3_fractal_context(gr, "Atlas")
    for created in (_spoof(datetime), _spoof(str)):
        gr = _getter(monkeypatch, "профиль", created)
        out = await l3.get_l3_fractal_context(gr, "Atlas")
        assert "Generated unknown" in out
    gr = _getter(monkeypatch, LyingStr("профиль"), LyingStr("2026-12-17"))
    out = await l3.get_l3_fractal_context(gr, "Atlas")
    assert "профиль" in out and "2026-12-17" in out
