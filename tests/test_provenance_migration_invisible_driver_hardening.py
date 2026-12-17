"""Invisible twins + driver leak/hang hardening for provenance migration."""
import asyncio

import pytest

from core import provenance_migration as pm
from core.provenance_migration import (
    apply_ready_plan,
    plan_legacy_artifact,
    scan_legacy_derived,
)

BLANKS = ["\u2800", "\u115f", "\u1160", "\ufffc", "\ue000", "\ufdd0",
          "\U0001fffe", "\u3164", "\uffa0", "\u034f", "\u17b4"]


def _rec(**kw):
    base = {"uuid": "ep1", "episode_kind": "chat_summary",
            "content": "x", "summarized_turns": ["t1"]}
    base.update(kw)
    return base


@pytest.mark.parametrize("b", BLANKS)
def test_invisible_uuid_twin_blocked(b):
    assert plan_legacy_artifact(_rec(uuid="ep1" + b))["status"] == \
        "BLOCKED_INVALID_UUID"
    assert plan_legacy_artifact(_rec(uuid=b * 3))["status"] == \
        "BLOCKED_INVALID_UUID"


@pytest.mark.parametrize("b", BLANKS)
def test_invisible_source_twin_blocked(b):
    assert plan_legacy_artifact(
        _rec(summarized_turns=["t1" + b]))["status"] == \
        "BLOCKED_INVALID_SOURCE_IDS"


@pytest.mark.parametrize("b", BLANKS)
def test_invisible_existing_provenance_not_migrated(b):
    assert plan_legacy_artifact(_rec(provenance_id=b * 3))["status"] == \
        "BLOCKED_INVALID_PROVENANCE"
    assert plan_legacy_artifact(
        _rec(provenance_id="prov:x" + b))["status"] == \
        "BLOCKED_INVALID_PROVENANCE"


def test_honest_still_ready_and_migrated():
    assert plan_legacy_artifact(_rec())["status"] == "READY"
    assert plan_legacy_artifact(
        _rec(provenance_id="prov:chat_summary:abc"))["status"] == \
        "ALREADY_MIGRATED"


class _Driver:
    def __init__(self, fn):
        self._fn = fn

    async def execute_query(self, *a, **kw):
        return await self._fn()


class _G:
    def __init__(self, fn):
        self.driver = _Driver(fn)


def test_scan_driver_error_clean():
    async def boom():
        raise RuntimeError("bolt://secret-host password=hunter2")
    with pytest.raises(RuntimeError) as ei:
        asyncio.run(scan_legacy_derived(_G(boom)))
    assert "secret" not in str(ei.value) and "hunter2" not in str(ei.value)


def test_scan_records_property_error_clean():
    class R:
        @property
        def records(self):
            raise RuntimeError("bolt://secret-host")
    async def ok():
        return R()
    with pytest.raises(RuntimeError) as ei:
        asyncio.run(scan_legacy_derived(_G(ok)))
    assert "secret" not in str(ei.value)


def test_scan_hung_driver_times_out(monkeypatch):
    monkeypatch.setattr(pm, "_DRIVER_TIMEOUT_SECONDS", 0.05)
    async def hang():
        await asyncio.sleep(10)
    with pytest.raises(TimeoutError):
        asyncio.run(scan_legacy_derived(_G(hang)))


def test_scan_corrupt_row_visible_not_fatal():
    class Evil:
        def keys(self):
            raise RuntimeError("bolt://secret-host")
    class R:
        records = [Evil(), _rec()]
    async def ok():
        return R()
    plans = asyncio.run(scan_legacy_derived(_G(ok)))
    assert [p["status"] for p in plans] == ["BLOCKED_INVALID_RECORD", "READY"]


def test_apply_driver_error_clean_and_hung(monkeypatch):
    plan = plan_legacy_artifact(_rec())
    assert plan["status"] == "READY"
    async def boom():
        raise RuntimeError("bolt://secret-host password=hunter2")
    with pytest.raises(RuntimeError) as ei:
        asyncio.run(apply_ready_plan(_G(boom), plan))
    assert "secret" not in str(ei.value)
    monkeypatch.setattr(pm, "_DRIVER_TIMEOUT_SECONDS", 0.05)
    async def hang():
        await asyncio.sleep(10)
    with pytest.raises(TimeoutError):
        asyncio.run(apply_ready_plan(_G(hang), plan))
