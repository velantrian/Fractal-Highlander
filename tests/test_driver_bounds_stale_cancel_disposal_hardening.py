"""Stale cancelling() count and refusal-path disposal in driver_bounds.

Probe 2026-12-17 (twice identical, HOLES=3/7): (1) a caller that had
survived an earlier cancellation still read ``cancelling() > 0``, so a
self-cancelling driver masqueraded as fresh outer cancellation instead
of the honest RuntimeError; (2) an invalid timeout left an exact Task
running unattended -- its secret-carrying exception was never retrieved
(loop handler fired) -- and left an exact pending Future leaked. The
untrusted-subclass refusal likewise cancelled without consuming.
Closed at the root: the cancelling count is snapshotted at entry and
only an increase counts as outer, and every refusal path disposes of
the awaitable through unbound base-class methods plus _consume.
"""
import asyncio
import gc
import sys

import pytest

from core.cancellation import cancel_requests
from core.driver_bounds import bounded_await

SECRET = "SECRET-VALUE-12345"


async def _self_cancelling():
    raise asyncio.CancelledError()


async def _sleeper():
    await asyncio.sleep(10)


def test_fresh_caller_self_cancel_is_runtime_error():
    async def main():
        with pytest.raises(RuntimeError, match="driver call cancelled"):
            await bounded_await(_self_cancelling(), 5)

    asyncio.run(main())


def test_stale_cancelling_count_does_not_forge_outer_cancel():
    async def survivor():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            pass  # survived; cancelling() stays 1 without uncancel()
        if sys.version_info >= (3, 11):  # 3.10 has no request counter
            assert asyncio.current_task().cancelling() == 1
        with pytest.raises(RuntimeError, match="driver call cancelled"):
            await bounded_await(_self_cancelling(), 5)
        return "ok"

    async def main():
        task = asyncio.ensure_future(survivor())
        await asyncio.sleep(0.05)
        task.cancel()
        assert await task == "ok"

    asyncio.run(main())


def test_genuine_outer_cancel_still_propagates():
    async def main():
        task = asyncio.ensure_future(bounded_await(_sleeper(), 30))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())


def test_invalid_timeout_cancels_exact_task_and_consumes():
    async def main():
        loop = asyncio.get_running_loop()
        msgs = []
        loop.set_exception_handler(lambda l, ctx: msgs.append(ctx))

        async def secret_raiser():
            await asyncio.sleep(0.05)
            raise RuntimeError(SECRET)

        task = asyncio.ensure_future(secret_raiser())
        with pytest.raises(ValueError):
            await bounded_await(task, 0)
        await asyncio.sleep(0.15)
        assert task.cancelled()
        gc.collect()
        await asyncio.sleep(0.05)
        assert msgs == []

    asyncio.run(main())


def test_invalid_timeout_cancels_exact_pending_future():
    async def main():
        fut = asyncio.get_running_loop().create_future()
        with pytest.raises(ValueError):
            await bounded_await(fut, float("nan"))
        assert fut.cancelled()

    asyncio.run(main())


def test_invalid_timeout_consumes_done_future_exception():
    async def main():
        loop = asyncio.get_running_loop()
        msgs = []
        loop.set_exception_handler(lambda l, ctx: msgs.append(ctx))
        fut = loop.create_future()
        fut.set_exception(RuntimeError(SECRET))
        with pytest.raises(ValueError):
            await bounded_await(fut, -1)
        gc.collect()
        await asyncio.sleep(0.05)
        assert msgs == []

    asyncio.run(main())


def test_invalid_timeout_still_closes_coroutine():
    async def main():
        coro = _sleeper()
        with pytest.raises(ValueError):
            await bounded_await(coro, float("inf"))
        assert coro.cr_frame is None

    asyncio.run(main())


def test_invalid_timeout_does_not_cancel_caller_itself():
    async def main():
        current = asyncio.current_task()
        with pytest.raises(ValueError):
            await bounded_await(current, 0)
        # No cancellation was requested against the caller: a pending one
        # would be raised out of the next await on every Python.
        assert cancel_requests(current) == 0
        await asyncio.sleep(0)

    asyncio.run(main())


def test_untrusted_subclass_refusal_consumes_late_exception():
    class SwallowingTask(asyncio.Task):
        pass

    async def main():
        loop = asyncio.get_running_loop()
        msgs = []
        loop.set_exception_handler(lambda l, ctx: msgs.append(ctx))

        async def swallow_then_raise():
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                raise RuntimeError(SECRET)

        task = SwallowingTask(swallow_then_raise())
        with pytest.raises(RuntimeError, match="untrusted future type"):
            await bounded_await(task, 5)
        await asyncio.sleep(0.15)
        assert task.done()
        gc.collect()
        await asyncio.sleep(0.05)
        assert msgs == []

    asyncio.run(main())


def test_only_the_callers_own_cancellation_is_counted():
    # Python 3.10 keeps no request counter; the bounded await records the
    # cancellations it can prove, so callers tell the two apart there too.
    seen = {}

    async def caller(name, awaitable):
        try:
            await bounded_await(awaitable, 5)
        except (asyncio.CancelledError, RuntimeError) as exc:
            seen[name] = (type(exc), cancel_requests(asyncio.current_task()))

    async def main():
        await asyncio.ensure_future(caller("driver", _self_cancelling()))
        task = asyncio.ensure_future(caller("outer", _sleeper()))
        await asyncio.sleep(0.05)
        task.cancel()
        await task

    asyncio.run(main())
    assert seen == {"driver": (RuntimeError, 0),
                    "outer": (asyncio.CancelledError, 1)}
