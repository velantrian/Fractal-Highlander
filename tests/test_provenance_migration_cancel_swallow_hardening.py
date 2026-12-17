"""Provenance-migration driver calls must actually be bounded.

Probed 2026-12-16: scan_legacy_derived used ``asyncio.wait_for``. A
driver swallowing ``CancelledError`` and returning after the 0.2s
budget attested its forged/late scan as a READY migration plan, and a
driver-raised ``TimeoutError`` leaked its raw message (bolt URI) while
masquerading as budget expiry. apply_ready_plan had the same outer
``wait_for`` shape. Both now use ``core.driver_bounds.bounded_await``;
the abandoned call is discarded, never attested, a timeout means the
write outcome is unknown (reconcile via re-scan), and outer
cancellation still propagates.
"""
import asyncio
import time

import pytest

from core import provenance_migration as pm
from core.provenance_migration import (
    apply_ready_plan,
    plan_legacy_artifact,
    scan_legacy_derived,
)

_REC = {"uuid": "ep1", "episode_kind": "chat_summary",
        "content": "x", "summarized_turns": ["t1"]}


class _Result:
    records = [_REC]


class _Driver:
    def __init__(self, fn):
        self._fn = fn

    async def execute_query(self, *a, **kw):
        return await self._fn()


class _G:
    def __init__(self, fn):
        self.driver = _Driver(fn)


async def _forge_scan():
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        return _Result()


async def _late_scan():
    # Swallows cancellation a bounded number of times so the abandoned
    # task still ends and loop shutdown is not delayed for long.
    for _ in range(20):
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            continue
    return _Result()


@pytest.mark.parametrize("fn", [_forge_scan, _late_scan])
def test_scan_forge_and_late_never_attest(fn, monkeypatch):
    monkeypatch.setattr(pm, "_DRIVER_TIMEOUT_SECONDS", 0.2)
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(scan_legacy_derived(_G(fn)))
    assert time.monotonic() - start < 2


def test_scan_driver_timeout_error_does_not_masquerade_or_leak():
    async def boom():
        raise TimeoutError("bolt://secret-host")
    with pytest.raises(RuntimeError) as ei:
        asyncio.run(scan_legacy_derived(_G(boom)))
    assert "secret" not in str(ei.value)


def test_apply_forge_never_attests_applied(monkeypatch):
    monkeypatch.setattr(pm, "_DRIVER_TIMEOUT_SECONDS", 0.2)
    plan = plan_legacy_artifact(dict(_REC))
    assert plan["status"] == "READY"

    async def forge_write():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            return type("X", (), {"records": [{"status": "updated"}]})()

    start = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(apply_ready_plan(_G(forge_write), plan))
    assert time.monotonic() - start < 2


def test_honest_scan_still_ready():
    async def ok():
        return _Result()
    plans = asyncio.run(scan_legacy_derived(_G(ok)))
    assert [p["status"] for p in plans] == ["READY"]


def test_outer_cancel_still_propagates(monkeypatch):
    monkeypatch.setattr(pm, "_DRIVER_TIMEOUT_SECONDS", 5.0)

    async def scenario():
        task = asyncio.ensure_future(scan_legacy_derived(_G(_late_scan)))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
