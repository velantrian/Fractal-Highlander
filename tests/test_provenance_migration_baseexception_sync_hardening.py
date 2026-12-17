"""Provenance-migration sync surface must not leak forged BaseExceptions.

Probed 2026-12-17 (HOLES=10/11): scan_legacy_derived evaluated
``graphiti.driver.execute_query(...)`` and ``result.records`` inside an
``except Exception`` arm, so a hostile driver property / sync raise /
records property throwing KeyboardInterrupt, SystemExit or a custom
BaseException escaped verbatim with its secret message, and a sync
TimeoutError/CancelledError masqueraded as budget expiry / outer
cancellation (bounded_await only converts BaseException raised inside
the awaitable). A hostile row mapping whose keys() raised a
BaseException likewise escaped the per-row guard. A non-ASCII plan
signature crashed apply_ready_plan with a raw TypeError from
hmac.compare_digest instead of the clean invalid-signature ValueError.
"""
import asyncio

import pytest

from core.provenance_migration import (
    apply_ready_plan,
    plan_legacy_artifact,
    scan_legacy_derived,
)

SECRET = "SECRET-bolt://x"
_REC = {"uuid": "ep-1", "episode_kind": "chat_summary",
        "content": "hello world", "summarized_turns": ["t-1"]}


class _Boom(BaseException):
    pass


_FORGED = [
    KeyboardInterrupt(SECRET),
    SystemExit(SECRET),
    _Boom(SECRET),
    TimeoutError(SECRET),
    asyncio.CancelledError(SECRET),
]


@pytest.mark.parametrize("exc", _FORGED,
                         ids=[type(e).__name__ for e in _FORGED])
def test_scan_driver_property_baseexception_clean(exc):
    class G:
        @property
        def driver(self):
            raise exc

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(scan_legacy_derived(G()))
    assert SECRET not in str(caught.value)


def test_scan_execute_query_property_and_sync_raise_clean():
    class D1:
        @property
        def execute_query(self):
            raise _Boom(SECRET)

    class D2:
        def execute_query(self, query):
            raise _Boom(SECRET)

    for driver in (D1(), D2()):
        graphiti = type("G", (), {"driver": driver})()
        with pytest.raises(RuntimeError) as caught:
            asyncio.run(scan_legacy_derived(graphiti))
        assert SECRET not in str(caught.value)


def test_scan_records_property_baseexception_clean():
    class Res:
        @property
        def records(self):
            raise _Boom(SECRET)

    class D:
        async def execute_query(self, query):
            return Res()

    graphiti = type("G", (), {"driver": D()})()
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(scan_legacy_derived(graphiti))
    assert SECRET not in str(caught.value)


def test_scan_hostile_row_keys_blocked_not_raised():
    class Row:
        def keys(self):
            raise _Boom(SECRET)

        def __getitem__(self, key):
            return None

    class Res:
        records = [Row(), dict(_REC)]

    class D:
        async def execute_query(self, query):
            return Res()

    graphiti = type("G", (), {"driver": D()})()
    plans = asyncio.run(scan_legacy_derived(graphiti))
    assert [p["status"] for p in plans] == ["BLOCKED_INVALID_RECORD", "READY"]


def test_scan_honest_ready_unchanged():
    class Res:
        records = [dict(_REC)]

    class D:
        async def execute_query(self, query):
            return Res()

    graphiti = type("G", (), {"driver": D()})()
    plans = asyncio.run(scan_legacy_derived(graphiti))
    assert plans[0]["status"] == "READY"
    assert plans[0]["uuid"] == "ep-1"


def test_apply_non_ascii_signature_clean_valueerror():
    plan = plan_legacy_artifact(dict(_REC))
    plan = {**plan, "plan_signature": "é" * 64}
    with pytest.raises(ValueError, match="signature"):
        asyncio.run(apply_ready_plan(object(), plan))
