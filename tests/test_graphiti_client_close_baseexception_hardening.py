"""Best-effort replaced-client close: hostile sync/async BaseException
surface must never block replacement or crash the caller's loop, and a
hanging scheduled close is bounded like the no-loop arm."""
import asyncio

import pytest

from core import graphiti_client as gc

SECRET = "bolt-secret-xyz"


class Boom(BaseException):
    pass


EXC = [KeyboardInterrupt(SECRET), SystemExit(SECRET), Boom(SECRET),
       asyncio.CancelledError(SECRET)]


@pytest.mark.parametrize("exc", EXC, ids=lambda e: type(e).__name__)
def test_hostile_close_property_never_blocks(exc):
    class Prop:
        @property
        def close(self):
            raise exc

    gc._close_client_best_effort(Prop())  # no loop

    async def run():
        gc._close_client_best_effort(Prop())

    asyncio.run(run())  # in loop


@pytest.mark.parametrize("exc", EXC, ids=lambda e: type(e).__name__)
def test_sync_close_raise_never_blocks(exc):
    class Sync:
        def close(self):
            raise exc

    gc._close_client_best_effort(Sync())

    async def run():
        gc._close_client_best_effort(Sync())

    asyncio.run(run())


@pytest.mark.parametrize("exc", EXC[:3], ids=lambda e: type(e).__name__)
def test_async_close_baseexception_does_not_crash_caller_loop(exc):
    class Async:
        async def close(self):
            raise exc

    gc._close_client_best_effort(Async())  # no loop

    async def run():
        gc._close_client_best_effort(Async())
        await asyncio.sleep(0.05)  # scheduled close settles

    asyncio.run(run())  # KeyboardInterrupt/SystemExit must not re-raise


def test_hanging_scheduled_close_is_bounded(monkeypatch):
    monkeypatch.setattr(gc, "_BEST_EFFORT_CLOSE_TIMEOUT_SECONDS", 0.2)

    async def hang():
        await asyncio.sleep(30)

    class Hanging:
        def close(self):
            return hang()

    async def run():
        gc._close_client_best_effort(Hanging())
        await asyncio.sleep(0.6)
        assert not gc._pending_closes

    asyncio.run(run())


def test_honest_close_still_runs():
    closed = []

    class Honest:
        async def close(self):
            closed.append(True)

    gc._close_client_best_effort(Honest())
    assert closed == [True]
    gc._close_client_best_effort(object())
    gc._close_client_best_effort(type("N", (), {"close": None})())
