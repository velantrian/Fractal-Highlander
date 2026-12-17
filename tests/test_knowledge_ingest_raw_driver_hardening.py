"""knowledge/ingest raw driver queries and shielded settlement are bounded.

2026-12-16 probe: all 12 execute_query sites in knowledge/ingest.py
were raw awaits -- a hanging driver hung episode_exists forever, a
driver-raised TimeoutError leaked its bolt URI with credentials and
masqueraded as budget expiry, a self-cancelling driver masqueraded
as outer cancellation. The cancel-path settlement was shielded but
unbounded, so a hanging settlement hung the cancellation itself.
Now every query goes through _execute (bounded_await) and settlement
through _bounded_settlement: shielded work may finish in the
background, its late result is discarded, and the original outcome
(cancellation / unconfirmed chunk) is never masked.
"""
import asyncio
import pathlib
import time
from types import SimpleNamespace

import pytest

from knowledge import ingest


@pytest.fixture(autouse=True)
def _small_budgets(monkeypatch):
    monkeypatch.setattr(ingest, "_DRIVER_TIMEOUT_S", 0.2)
    monkeypatch.setattr(ingest, "_SETTLEMENT_TIMEOUT_S", 0.2)


def _graphiti(behaviour):
    async def execute_query(query, **params):
        return await behaviour()
    return SimpleNamespace(driver=SimpleNamespace(execute_query=execute_query))


async def _hang():
    await asyncio.sleep(30)


async def _swallow_then(value):
    # Finite swallowing so teardown can reap the abandoned task.
    try:
        await asyncio.sleep(0.3)
    except asyncio.CancelledError:
        pass
    return value


def _records(rows):
    return SimpleNamespace(records=rows)


def test_hanging_driver_times_out_honestly():
    async def main():
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="timed out"):
            await ingest.episode_exists(_graphiti(_hang), "fp1", "content")
        assert time.monotonic() - t0 < 1.0
    asyncio.run(main())


def test_forged_late_records_not_attested():
    async def behaviour():
        return await _swallow_then(_records([{"uuid": "ep1", "confirmed": True}]))
    async def main():
        with pytest.raises(RuntimeError, match="timed out"):
            await ingest.episode_exists(_graphiti(behaviour), "fp1", "content")
    asyncio.run(main())


def test_driver_timeout_error_does_not_leak_or_masquerade():
    async def behaviour():
        raise TimeoutError("bolt://user:secretpw@secret-host:7687")
    async def main():
        with pytest.raises(RuntimeError) as caught:
            await ingest.episode_exists(_graphiti(behaviour), "fp1", "content")
        assert "secret" not in str(caught.value)
        assert "timed out" not in str(caught.value)
    asyncio.run(main())


def test_driver_self_cancel_is_not_outer_cancellation():
    async def behaviour():
        raise asyncio.CancelledError()
    async def main():
        with pytest.raises(RuntimeError, match="failed"):
            await ingest.episode_exists(_graphiti(behaviour), "fp1", "content")
    asyncio.run(main())


def test_outer_cancel_propagates():
    async def main():
        task = asyncio.ensure_future(
            ingest.episode_exists(_graphiti(_hang), "fp1", "content"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(main())


def test_honest_reply_still_attested():
    async def behaviour():
        return _records([{"uuid": "ep1", "confirmed": True}])
    async def main():
        assert await ingest.episode_exists(
            _graphiti(behaviour), "fp1", "content") is True
    asyncio.run(main())


def test_no_raw_execute_query_left_in_ingest():
    source = pathlib.Path(ingest.__file__).read_text(encoding="utf-8")
    # Only the _execute helper itself may touch the driver directly.
    assert source.count("graphiti.driver.execute_query(") == 1
    assert "asyncio.shield(_settle" not in source
    assert "asyncio.shield(_contain" not in source


def test_settlement_hang_is_bounded_and_unconfirmed():
    async def main():
        t0 = time.monotonic()
        result = await ingest._bounded_settlement(_hang(), what="probe")
        assert result is None
        assert time.monotonic() - t0 < 1.0
    asyncio.run(main())


def test_settlement_honest_result_returned():
    async def honest():
        return "released"
    async def main():
        assert await ingest._bounded_settlement(
            honest(), what="probe") == "released"
    asyncio.run(main())


def test_settlement_self_cancel_does_not_mask_caller():
    async def self_cancel():
        raise asyncio.CancelledError()
    async def main():
        assert await ingest._bounded_settlement(
            self_cancel(), what="probe") is None
    asyncio.run(main())


def test_outer_cancel_during_settlement_propagates():
    async def main():
        task = asyncio.ensure_future(
            ingest._bounded_settlement(_hang(), what="probe"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(main())


def test_cancelled_caller_settlement_still_bounded():
    # The ingest cancel path: caller already cancelled, settlement
    # hangs -- the cancellation must still surface in budget, and a
    # settlement that finishes honestly must not swallow it either.
    async def hanging_settlement_caller():
        try:
            await _hang()
        except asyncio.CancelledError:
            await ingest._bounded_settlement(_hang(), what="probe")
            raise
    async def main():
        task = asyncio.ensure_future(hanging_settlement_caller())
        await asyncio.sleep(0.05)
        t0 = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert time.monotonic() - t0 < 1.0
    asyncio.run(main())
