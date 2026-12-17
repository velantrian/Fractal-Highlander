"""Cancel-swallowing driver must not attest forged/late dedupe results.

2026-12-16 probe: queries/dedupe used asyncio.wait_for at all four
driver boundaries (episode fetch, set_fingerprint, mark_duplicate,
purge_deleted). A driver swallowing CancelledError attested forged
episodes and forged write counts (updated=1, purged=999) at the
budget and late ones at 7x it; a driver-raised TimeoutError
masqueraded as budget expiry and a self-cancel escaped as outer
cancellation. bounded_await discards the abandoned reply, never
attests it; only real expiry is TimeoutError, driver
TimeoutError/self-cancel are clean RuntimeError, outer cancellation
still propagates. (mcp_server/server was closed by a parallel cycle
the same evening; this file covers queries/dedupe only.)
"""
import asyncio
import time

import pytest

import queries.dedupe as dd

FP = "a" * 64


@pytest.fixture(autouse=True)
def _small_budget(monkeypatch):
    monkeypatch.setattr(dd, "_DRIVER_TIMEOUT", 0.2)


class _Result:
    def __init__(self, records):
        self.records = records


_FORGED = {
    "fetch": _Result([{"uuid": "forged-1", "text": "FORGED",
                       "group_id": "personal", "created_at": None,
                       "reference_time": None}]),
    "set_fingerprint": _Result([{"updated": 1}]),
    "mark_duplicate": _Result([{"updated": 1}]),
    "purge": _Result([{"purged": 999}]),
}

_CALLS = {
    "fetch": lambda d: dd.fetch_episodes_with_stats(d),
    "set_fingerprint": lambda d: dd.set_fingerprint(
        d, "ep-1", FP, group_id="personal"),
    "mark_duplicate": lambda d: dd.mark_duplicate(
        d, "ep-1", "ep-2", group_id="personal"),
    "purge": lambda d: dd.purge_deleted(d, 30, group_id="personal"),
}


def _driver(mode, key):
    class Driver:
        def execute_query(self, q, **kw):
            async def run():
                if mode == "forge":
                    try:
                        await asyncio.sleep(0.3)
                    except asyncio.CancelledError:
                        pass
                    return _FORGED[key]
                if mode == "late":
                    for _ in range(5):
                        try:
                            await asyncio.sleep(0.3)
                        except asyncio.CancelledError:
                            pass
                    return _FORGED[key]
                if mode == "driver_timeout":
                    raise TimeoutError("driver-internal")
                if mode == "self_cancel":
                    raise asyncio.CancelledError()
                if mode == "hang":
                    await asyncio.sleep(10)
                return _FORGED[key]  # honest, in budget
            return run()
    return Driver()


@pytest.mark.asyncio
@pytest.mark.parametrize("key", sorted(_CALLS))
@pytest.mark.parametrize("mode", ["forge", "late"])
async def test_forged_or_late_reply_discarded_real_timeout(key, mode):
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        await _CALLS[key](_driver(mode, key))
    assert time.monotonic() - start < 0.6


@pytest.mark.asyncio
@pytest.mark.parametrize("key", sorted(_CALLS))
@pytest.mark.parametrize("mode", ["driver_timeout", "self_cancel"])
async def test_driver_timeout_and_self_cancel_are_clean_runtime_error(
        key, mode):
    with pytest.raises(RuntimeError):
        await _CALLS[key](_driver(mode, key))


@pytest.mark.asyncio
@pytest.mark.parametrize("key", sorted(_CALLS))
async def test_outer_cancel_still_propagates(key):
    task = asyncio.ensure_future(_CALLS[key](_driver("hang", key)))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_honest_replies_still_attested():
    stats = await dd.fetch_episodes_with_stats(_driver("honest", "fetch"))
    assert [e["uuid"] for e in stats.episodes] == ["forged-1"]
    await dd.set_fingerprint(
        _driver("honest", "set_fingerprint"), "ep-1", FP,
        group_id="personal")
    await dd.mark_duplicate(
        _driver("honest", "mark_duplicate"), "ep-1", "ep-2",
        group_id="personal")
    assert await dd.purge_deleted(
        _driver("honest", "purge"), 30, group_id="personal") == 999
