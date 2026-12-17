"""core/late_writes._rows driver queries are bounded.

2026-12-16 probe: _rows (also imported by core.settlement) awaited
execute_query raw -- a hanging driver hung the erasure fence and
settlement forever, a driver-raised TimeoutError leaked its bolt URI
with credentials and masqueraded as budget expiry, a self-cancelling
driver masqueraded as outer cancellation, and generic driver errors
leaked their message. Now the query goes through bounded_await:
abandoned replies are discarded, never attested; only real expiry
reads "timed out"; failures attest nothing and leak nothing. A
timed-out settlement mutation stays unsettled for the next sweep
(unknown, reconcile), never "did not happen".
"""
import asyncio
import time
from types import SimpleNamespace

import pytest

from core import late_writes as lw


@pytest.fixture(autouse=True)
def _small_budget(monkeypatch):
    monkeypatch.setattr(lw, "_DRIVER_TIMEOUT_S", 0.2)


def _graphiti(behaviour):
    async def execute_query(cypher, **params):
        return await behaviour()
    return SimpleNamespace(driver=SimpleNamespace(execute_query=execute_query))


def _records(rows):
    return SimpleNamespace(records=rows)


async def _hang():
    await asyncio.sleep(30)
    return _records([{"id": "late"}])


def test_hanging_driver_times_out_honestly():
    async def main():
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="timed out"):
            await lw._rows(_graphiti(_hang), "RETURN 1")
        assert time.monotonic() - t0 < 1.0
    asyncio.run(main())


def test_cancel_swallowing_forge_never_attested():
    async def forge():
        try:
            await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            pass
        return _records([{"id": "FORGED"}])

    async def main():
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="timed out"):
            await lw._rows(_graphiti(forge), "RETURN 1")
        assert time.monotonic() - t0 < 1.0
    asyncio.run(main())


def test_driver_timeout_error_does_not_leak_or_masquerade():
    async def behaviour():
        raise TimeoutError("bolt://user:secretpw@secret-host")

    async def main():
        with pytest.raises(RuntimeError, match="query failed") as caught:
            await lw._rows(_graphiti(behaviour), "RETURN 1")
        assert "secret" not in str(caught.value)
    asyncio.run(main())


def test_sync_raising_driver_timeout_is_not_budget_expiry():
    def execute_query(cypher, **params):
        raise TimeoutError("bolt://user:secretpw@secret-host")

    graphiti = SimpleNamespace(driver=SimpleNamespace(execute_query=execute_query))

    async def main():
        with pytest.raises(RuntimeError, match="query failed") as caught:
            await lw._rows(graphiti, "RETURN 1")
        assert "secret" not in str(caught.value)
    asyncio.run(main())


def test_self_cancel_does_not_masquerade_as_outer():
    async def behaviour():
        raise asyncio.CancelledError()

    async def main():
        with pytest.raises(RuntimeError, match="query failed"):
            await lw._rows(_graphiti(behaviour), "RETURN 1")
    asyncio.run(main())


def test_generic_driver_error_does_not_leak():
    async def behaviour():
        raise RuntimeError("bolt://user:secretpw@secret-host refused")

    async def main():
        with pytest.raises(RuntimeError, match="query failed") as caught:
            await lw._rows(_graphiti(behaviour), "RETURN 1")
        assert "secret" not in str(caught.value)
    asyncio.run(main())


def test_records_property_failure_does_not_leak_or_masquerade():
    class Hostile:
        @property
        def records(self):
            raise RuntimeError("bolt://user:secretpw@secret-host")

    class Cancelling:
        @property
        def records(self):
            raise asyncio.CancelledError()

    async def main():
        for result in (Hostile(), Cancelling()):
            async def behaviour(result=result):
                return result
            with pytest.raises(RuntimeError, match="query failed") as caught:
                await lw._rows(_graphiti(behaviour), "RETURN 1")
            assert "secret" not in str(caught.value)
    asyncio.run(main())


def test_outer_cancellation_still_propagates():
    async def main():
        task = asyncio.ensure_future(lw._rows(_graphiti(_hang), "RETURN 1"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(main())


def test_honest_rows_still_attested():
    async def behaviour():
        return _records([{"id": "ok"}, {"id": "ok2"}])

    async def main():
        rows = await lw._rows(_graphiti(behaviour), "RETURN 1")
        assert rows == [{"id": "ok"}, {"id": "ok2"}]
        assert rows.truncated is False
    asyncio.run(main())
