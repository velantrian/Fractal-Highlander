"""bounded_await must attest only really-completed work (probe 2026-12-16).

A Future/Task subclass with forged done()/result()/exception()/
add_done_callback() must not forge success, leak secrets on the
timeout/cancel paths, or mask outer cancellation; a hostile close()
must not mask the invalid-timeout ValueError; absurd timeouts are
rejected cleanly; a driver-raised TimeoutError must not masquerade
as budget expiry.
"""
import asyncio

import pytest

from core.driver_bounds import _consume, bounded_await

SECRET = "SECRET-bolt://user:pw@host"


async def _ok():
    return 42


class EvilFuture(asyncio.Future):
    def done(self):
        return True  # never set_result underneath

    def result(self):
        return "FORGED-OK"

    def cancelled(self):
        return False


class EvilTask(asyncio.Task):
    def done(self):
        return True

    def result(self):
        return "FORGED-TASK"


class EvilExcFuture(asyncio.Future):
    def cancel(self, *a):
        return True  # claims cancel, never settles

    def cancelled(self):
        return False

    def exception(self):
        raise RuntimeError(SECRET)


class DoneAfterCancel(asyncio.Future):
    def __init__(self):
        super().__init__()
        self._d = False

    def done(self):
        return self._d

    def cancel(self, *a):
        self._d = True
        return True

    def cancelled(self):
        return False

    def exception(self):
        raise RuntimeError(SECRET)


class ConsumeLeak(asyncio.Future):
    def cancel(self, *a):
        return True  # never settles in grace

    def cancelled(self):
        return False

    def exception(self):
        raise RuntimeError(SECRET)


class CallbackForge(asyncio.Future):
    def add_done_callback(self, cb, *, context=None):
        raise RuntimeError(SECRET)


class HostileCloseProp:
    @property
    def close(self):
        raise RuntimeError(SECRET)

    def __await__(self):
        yield from _ok().__await__()


class HostileCloseCall:
    def close(self):
        raise RuntimeError(SECRET)

    def __await__(self):
        yield from _ok().__await__()


def _settle_underlying(fut):
    try:
        asyncio.Future.set_result(fut, 1)
    except Exception:
        pass


def test_evil_future_forged_result_not_attested():
    async def main():
        fut = EvilFuture()
        with pytest.raises(RuntimeError) as ei:
            await bounded_await(fut, timeout=0.05)
        assert "FORGED" not in str(ei.value) and SECRET not in str(ei.value)
        await asyncio.sleep(0.05)

    asyncio.run(main())


def test_evil_task_refused_not_forged():
    async def main():
        task = EvilTask(_ok())
        with pytest.raises(RuntimeError) as ei:
            await bounded_await(task, timeout=1.0)
        assert "FORGED" not in str(ei.value)
        await asyncio.sleep(0.05)  # underlying really cancelled

    asyncio.run(main())


@pytest.mark.parametrize("make", [EvilExcFuture, DoneAfterCancel])
def test_timeout_path_exception_forgery_does_not_leak(make):
    async def main():
        fut = make()
        with pytest.raises(RuntimeError) as ei:
            await bounded_await(fut, timeout=0.05)
        assert SECRET not in str(ei.value)
        await asyncio.sleep(0.05)

    asyncio.run(main())


def test_consume_never_throws_into_loop_handler():
    async def main():
        loop = asyncio.get_running_loop()
        errors = []
        loop.set_exception_handler(
            lambda l, c: errors.append(c.get("exception") or c.get("message")))
        # subclass refused cleanly; nothing reaches the loop handler
        fut = ConsumeLeak()
        with pytest.raises(RuntimeError):
            await bounded_await(fut, timeout=0.05)
        await asyncio.sleep(0.1)
        assert errors == []
        # _consume itself never throws, even on a forged task object
        _consume(ConsumeLeak())
        # abandoned swallowing driver that later raises: consumed quietly
        async def swallow_then_raise():
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                await asyncio.sleep(0.05)
                raise RuntimeError(SECRET)

        with pytest.raises(TimeoutError):
            await bounded_await(swallow_then_raise(), timeout=0.05)
        await asyncio.sleep(0.3)
        assert errors == []

    asyncio.run(main())


def test_callback_forgery_does_not_mask_outer_cancellation():
    async def main():
        # refused before any callback registration can forge/throw;
        # outer cancellation of a legal call still propagates cleanly
        fut = CallbackForge()
        with pytest.raises(RuntimeError) as ei:
            await bounded_await(fut, timeout=30)
        assert SECRET not in str(ei.value)
        task = asyncio.ensure_future(bounded_await(asyncio.sleep(10), timeout=30))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)

    asyncio.run(main())


@pytest.mark.parametrize("obj", [HostileCloseProp(), HostileCloseCall()])
def test_hostile_close_does_not_mask_invalid_timeout(obj):
    async def main():
        with pytest.raises(ValueError) as ei:
            await bounded_await(obj, timeout=0)
        assert SECRET not in str(ei.value)

    asyncio.run(main())


@pytest.mark.parametrize("bad", [10**400, -10**400, 10**308, 1e308, 3601, 3600.5])
def test_absurd_timeout_rejected_and_coroutine_closed(bad):
    async def main():
        coro = _ok()
        with pytest.raises(ValueError):
            await bounded_await(coro, timeout=bad)
        assert coro.cr_frame is None  # closed, not leaked

    asyncio.run(main())


def test_driver_timeout_error_does_not_masquerade_as_budget_expiry():
    class DriverTimeout(TimeoutError):
        pass

    async def fake_timeout():
        raise DriverTimeout(SECRET)

    async def main():
        with pytest.raises(RuntimeError) as ei:
            await bounded_await(fake_timeout(), timeout=5)
        assert not isinstance(ei.value, TimeoutError)
        assert SECRET not in str(ei.value)

    asyncio.run(main())


def test_real_budget_expiry_is_clean_timeout():
    async def main():
        with pytest.raises(TimeoutError) as ei:
            await bounded_await(asyncio.sleep(10), timeout=0.05)
        assert str(ei.value) == "driver call timed out"

    asyncio.run(main())


def test_legal_inputs_preserved():
    async def boom():
        raise ValueError("driver down")

    async def main():
        loop = asyncio.get_running_loop()
        assert await bounded_await(_ok(), timeout=1.0) == 42
        assert await bounded_await(_ok(), timeout=1) == 42
        assert await bounded_await(_ok(), timeout=3600) == 42  # cap edge
        assert await bounded_await(asyncio.ensure_future(_ok()), timeout=1.0) == 42

        done_fut = loop.create_future()
        done_fut.set_result(7)
        assert await bounded_await(done_fut, timeout=1.0) == 7

        pending_fut = loop.create_future()
        waiter = asyncio.ensure_future(bounded_await(pending_fut, timeout=5))
        await asyncio.sleep(0.02)
        pending_fut.set_result(9)
        assert await waiter == 9

        with pytest.raises(ValueError, match="driver down"):
            await bounded_await(boom(), timeout=1.0)

        cancelled_fut = loop.create_future()
        cancelled_fut.cancel()
        with pytest.raises(RuntimeError):
            await bounded_await(cancelled_fut, timeout=1.0)

        task = asyncio.ensure_future(bounded_await(asyncio.sleep(10), timeout=30))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
