"""core/erasure_guard raw driver queries are bounded.

2026-12-16 probe: all 12 execute_query sites in core/erasure_guard.py
were raw awaits -- a hanging driver hung the erasure fence forever, a
driver-raised TimeoutError leaked its bolt URI with credentials and
masqueraded as budget expiry, a self-cancelling driver masqueraded as
outer cancellation, and a generic driver error leaked its message.
Now every query goes through _execute (bounded_await): abandoned
replies are discarded, never attested; only real expiry reads "timed
out"; the plain driver error code (needed by _create_schema for
AlreadyExists) is carried over, the message never is.
"""
import asyncio
import pathlib
import time
from types import SimpleNamespace

import pytest

from core import erasure_guard as eg


@pytest.fixture(autouse=True)
def _small_budget(monkeypatch):
    monkeypatch.setattr(eg, "_DRIVER_TIMEOUT_S", 0.2)


def _graphiti(behaviour):
    async def execute_query(query, **params):
        return await behaviour()
    return SimpleNamespace(driver=SimpleNamespace(execute_query=execute_query))


def _records(rows):
    return SimpleNamespace(records=rows)


async def _hang():
    await asyncio.sleep(30)


def test_hanging_driver_times_out_honestly():
    async def main():
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="timed out"):
            await eg.read_erasure_state(_graphiti(_hang))
        assert time.monotonic() - t0 < 1.0
    asyncio.run(main())


def test_cancel_swallowing_forge_never_attested():
    async def forge():
        try:
            await asyncio.sleep(0.3)
        except asyncio.CancelledError:
            pass
        return _records([{"revision": 999, "open": False}])

    async def main():
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="timed out"):
            await eg.read_erasure_state(_graphiti(forge))
        assert time.monotonic() - t0 < 1.0
    asyncio.run(main())


def test_driver_timeout_error_does_not_leak_or_masquerade():
    async def behaviour():
        raise TimeoutError("bolt://user:secretpw@secret-host")

    async def main():
        with pytest.raises(RuntimeError, match="query failed") as caught:
            await eg.read_erasure_state(_graphiti(behaviour))
        assert "secret" not in str(caught.value)
    asyncio.run(main())


def test_self_cancel_does_not_masquerade_as_outer():
    async def behaviour():
        raise asyncio.CancelledError()

    async def main():
        with pytest.raises(RuntimeError, match="query failed"):
            await eg.read_erasure_state(_graphiti(behaviour))
    asyncio.run(main())


def test_outer_cancel_still_propagates():
    async def main():
        task = asyncio.ensure_future(
            eg.read_erasure_state(_graphiti(_hang)))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(main())


def test_forbidden_keeps_plain_code_but_not_message():
    class FakeExc(Exception):
        code = "Neo.ClientError.Security.Forbidden"

    async def behaviour():
        raise FakeExc("bolt://user:secretpw@secret-host forbidden")

    async def main():
        with pytest.raises(RuntimeError, match="query failed") as caught:
            await eg.ensure_erasure_constraints(_graphiti(behaviour))
        assert caught.value.code == "Neo.ClientError.Security.Forbidden"
        assert "secret" not in str(caught.value)
    asyncio.run(main())


def test_already_exists_still_swallowed():
    class ExistsExc(Exception):
        code = "Neo.ClientError.Schema.EquivalentSchemaRuleAlreadyExists"

    async def behaviour():
        raise ExistsExc("bolt://user:secretpw@secret-host")

    async def main():
        await eg.ensure_erasure_constraints(_graphiti(behaviour))
    asyncio.run(main())


def test_forged_code_with_secret_not_carried():
    class FakeExc(Exception):
        code = "bolt://user:secretpw@secret-host AlreadyExists"

    async def behaviour():
        raise FakeExc("x")

    async def main():
        with pytest.raises(RuntimeError, match="query failed") as caught:
            await eg.ensure_erasure_constraints(_graphiti(behaviour))
        assert getattr(caught.value, "code", None) is None
        assert "secret" not in str(caught.value)
    asyncio.run(main())


def test_honest_state_still_attested():
    async def behaviour():
        return _records([{"revision": 3, "open": True}])

    async def main():
        assert await eg.read_erasure_state(_graphiti(behaviour)) == (3, True)
    asyncio.run(main())


def test_no_raw_execute_query_outside_execute():
    src = pathlib.Path(eg.__file__).read_text()
    assert src.count(".driver.execute_query(") == 1  # inside _execute only
