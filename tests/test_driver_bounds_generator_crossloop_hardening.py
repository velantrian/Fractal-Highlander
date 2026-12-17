"""Driver bounds generator-coroutine / cross-loop hardening (2026-12-17).

Probed: a types.coroutine generator was neither closed nor consumed on
the invalid-timeout refusal path (only exact CoroutineType was), leaking
the un-awaited driver call; an exact Future/Task bound to another event
loop was awaited anyway, surfacing asyncio's repr-carrying RuntimeError
(task/future reprs in caller logs) and leaving the foreign task pending
to be destroyed, while refusal disposal cancelled a foreign-loop future
from the wrong loop (not thread-safe if that loop runs elsewhere).
"""
import asyncio
import types

import pytest

from core.driver_bounds import bounded_await


def test_invalid_timeout_closes_generator_coroutine():
    @types.coroutine
    def gen():
        yield

    async def main():
        generator = gen()
        with pytest.raises(ValueError):
            await bounded_await(generator, -1)
        assert generator.gi_frame is None  # closed, not leaked

    asyncio.run(main())


def test_honest_generator_coroutine_still_works():
    @types.coroutine
    def gen():
        yield from asyncio.sleep(0).__await__()
        return 42

    async def main():
        assert await bounded_await(gen(), 5) == 42

    asyncio.run(main())


def test_cross_loop_pending_future_refused_cleanly():
    loop2 = asyncio.new_event_loop()
    fut = loop2.create_future()
    try:
        async def main():
            with pytest.raises(RuntimeError) as caught:
                await bounded_await(fut, 5)
            assert "different loop" in str(caught.value)
            assert "Task" not in str(caught.value)  # no repr leak

        asyncio.run(main())
        # Foreign future is its own loop's responsibility: untouched.
        assert not fut.done()
    finally:
        fut.cancel()
        loop2.close()


def test_cross_loop_task_refused_cleanly():
    loop2 = asyncio.new_event_loop()

    async def inner():
        return 7

    task = loop2.create_task(inner())
    try:
        async def main():
            with pytest.raises(RuntimeError) as caught:
                await bounded_await(task, 5)
            assert "different loop" in str(caught.value)

        asyncio.run(main())
        assert not task.done()
    finally:
        task.cancel()
        loop2.run_until_complete(asyncio.gather(task, return_exceptions=True))
        loop2.close()


def test_invalid_timeout_does_not_cancel_cross_loop_future():
    loop2 = asyncio.new_event_loop()
    fut = loop2.create_future()
    try:
        async def main():
            with pytest.raises(ValueError):
                await bounded_await(fut, -1)

        asyncio.run(main())
        assert not fut.cancelled()
    finally:
        fut.cancel()
        loop2.close()


def test_same_loop_future_still_works():
    async def main():
        fut = asyncio.get_running_loop().create_future()
        fut.set_result("ok")
        assert await bounded_await(fut, 5) == "ok"

    asyncio.run(main())
