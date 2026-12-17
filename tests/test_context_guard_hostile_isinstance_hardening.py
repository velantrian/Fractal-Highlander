"""Hardening: hostile __class__ vs context_guard classification gates.

Every isinstance site in core/context_guard consulted __class__: a
hostile property raising KeyboardInterrupt/SystemExit/custom
BaseException escaped the fail-soft receipt verbatim with its secret
(status/reason/mode/text/source_ids/failed_scopes/sources/counts/
records), and a __class__ spoof passed isinstance only to crash raw
in the unbound base reads (probe HOLES=74/100, 2026-12-17).
Classification is by real type now; real subclasses still read
through the base class, hostile values attest nothing, and an
unreadable failed_scopes still degrades fail-closed as "unknown".
"""
import asyncio
from types import SimpleNamespace

import pytest

from core.context_guard import (
    build_context_receipt,
    degraded_context,
    persist_recall_guard_metadata,
    recall_guard_fields,
)

SECRET = "SECRET-CONTEXT-GUARD-0752"
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


class _Custom(BaseException):
    pass


EXCS.append(_Custom)


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


def _spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls
    return S()


def _ctx(**kw):
    base = dict(text="hello memory", token_estimate=5,
                sources={"episodes": 1}, source_ids=["ep-1"],
                failed_scopes=[])
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.mark.parametrize("exc", EXCS)
@pytest.mark.parametrize("field", ["status", "reason", "requested_mode"])
def test_hostile_receipt_fields_attest_nothing(exc, field):
    receipt = build_context_receipt(
        query="q", context=_ctx(), **{field: _hostile(exc)})
    assert SECRET not in repr(receipt)
    if field == "status":
        assert receipt.status == "UNKNOWN"


@pytest.mark.parametrize("exc", EXCS)
@pytest.mark.parametrize("kw", [
    {"text": "HOSTILE"},
    {"source_ids": ["ep-1", "HOSTILE"]},
    {"failed_scopes": ["HOSTILE"]},
    {"sources": {"HOSTILE": 3, "episodes": 1}},
])
def test_hostile_context_parts_drop_cleanly(exc, kw):
    kw = {k: ([_hostile(exc) if v == "HOSTILE" else v for v in val]
              if isinstance(val, list)
              else {_hostile(exc) if kk == "HOSTILE" else kk: vv
                    for kk, vv in val.items()} if isinstance(val, dict)
              else _hostile(exc))
          for k, val in kw.items()}
    receipt = build_context_receipt(query="q", context=_ctx(**kw))
    assert SECRET not in repr(receipt)


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_containers_fail_soft_or_closed(exc):
    receipt = build_context_receipt(
        query="q", context=_ctx(), source_ids=_hostile(exc))
    assert receipt.source_ids == []
    receipt = build_context_receipt(
        query="q", context=_ctx(sources=_hostile(exc)))
    assert receipt.source_counts == {}
    # Unreadable failure state is not a clean one.
    receipt = build_context_receipt(
        query="q", context=_ctx(failed_scopes=_hostile(exc)), status="OK")
    assert receipt.status == "DEGRADED_PARTIAL"
    assert "unknown" in receipt.reason


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_degraded_and_guard(exc):
    result = degraded_context(
        query="q", status=_hostile(exc), reason=_hostile(exc),
        max_tokens=10)
    assert result.receipt.status == "DEGRADED_ERROR"
    assert SECRET not in repr(result.receipt)
    receipt = SimpleNamespace(
        status="OK", source_counts=_hostile(exc),
        context_sha256="a" * 64, query_sha256="b" * 64,
        token_estimate=5, source_ids=["ep-1"])
    fields = recall_guard_fields(receipt)
    assert fields["recall_derived"] is False
    assert SECRET not in repr(fields)


@pytest.mark.parametrize("cls", [str, list, tuple, dict, bytes])
def test_spoofed_class_never_crashes_or_attests(cls):
    receipt = build_context_receipt(
        query="q", context=_ctx(text=_spoof(cls), sources=_spoof(cls)),
        status=_spoof(cls), source_ids=_spoof(cls))
    assert receipt.status == "UNKNOWN"
    assert receipt.source_ids == []
    assert receipt.source_counts == {}
    receipt = build_context_receipt(
        query="q", context=_ctx(failed_scopes=_spoof(cls)), status="OK")
    assert receipt.status == "DEGRADED_PARTIAL"


class _FakeDriver:
    def __init__(self, result):
        self.result = result

    async def execute_query(self, *args, **kwargs):
        return self.result


def _persist(result, uuid="ep-1"):
    graphiti = SimpleNamespace(driver=_FakeDriver(result))
    return asyncio.run(persist_recall_guard_metadata(
        graphiti, episode_uuid=uuid, context_receipt=None))


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_persist_records_refuse_cleanly(exc):
    with pytest.raises(LookupError):
        _persist(SimpleNamespace(records=_hostile(exc)))
    with pytest.raises(LookupError):
        _persist(SimpleNamespace(records=[_hostile(exc)]))
    with pytest.raises(ValueError):
        _persist(SimpleNamespace(records=[{"uuid": "ep-1"}]),
                 uuid=_hostile(exc))


@pytest.mark.parametrize("cls", [list, tuple, dict])
def test_spoofed_persist_records_refuse_cleanly(cls):
    with pytest.raises(LookupError):
        _persist(SimpleNamespace(records=_spoof(cls)))
    with pytest.raises(LookupError):
        _persist(SimpleNamespace(records=[_spoof(cls)]))


def test_real_subclasses_and_honest_paths_stand():
    class S(str):
        pass

    class L(list):
        pass

    class D(dict):
        pass

    receipt = build_context_receipt(
        query="q",
        context=_ctx(text=S("hello memory"), sources=D(episodes=2),
                     source_ids=L(["ep-1"]), failed_scopes=(S("personal"),)),
        status=S("OK"))
    assert receipt.status == "DEGRADED_PARTIAL"
    assert receipt.source_ids == ["ep-1"]
    assert receipt.source_counts == {"episodes": 2}
    assert _persist(SimpleNamespace(records=[{"uuid": "ep-1"}]))[
        "episode_uuid"] == "ep-1"
    with pytest.raises(TypeError):
        build_context_receipt(query="q", context=_ctx(), source_ids="ep-1")
