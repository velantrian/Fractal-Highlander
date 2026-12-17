"""Driver-raised BaseExceptions must not kill the process (probe 2026-12-16).

KeyboardInterrupt/SystemExit raised inside the driver coroutine were
re-raised by asyncio out of the task step: the caller saw a forged
CancelledError and the secret-carrying exception then terminated the
process at loop shutdown, bypassing every caller's ``except
Exception``. GeneratorExit propagated verbatim. All three now become
a plain RuntimeError inside our own task. Outer cancellation and
honest driver exceptions are unaffected.
"""
import asyncio

import pytest

from core.driver_bounds import bounded_await

SECRET = "SECRET-TOKEN-xyz"


@pytest.mark.parametrize(
    "exc_type", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_driver_base_exception_converted(exc_type):
    async def main():
        async def boom():
            raise exc_type(SECRET)

        with pytest.raises(RuntimeError) as caught:
            await bounded_await(boom(), 5)
        assert SECRET not in str(caught.value)
        assert exc_type.__name__ in str(caught.value)

    asyncio.run(main())


@pytest.mark.parametrize(
    "exc_type", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_done_future_base_exception_converted(exc_type):
    async def main():
        future = asyncio.get_running_loop().create_future()
        future.set_exception(exc_type(SECRET))
        with pytest.raises(RuntimeError) as caught:
            await bounded_await(future, 5)
        assert SECRET not in str(caught.value)

    asyncio.run(main())


def test_honest_value_and_exception_unchanged():
    async def main():
        async def ok():
            return 42

        assert await bounded_await(ok(), 5) == 42

        async def honest():
            raise ValueError("driver said no")

        with pytest.raises(ValueError, match="driver said no"):
            await bounded_await(honest(), 5)

    asyncio.run(main())


def test_outer_cancellation_still_propagates():
    async def main():
        async def slow():
            await asyncio.sleep(60)

        task = asyncio.ensure_future(bounded_await(slow(), 30))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())


def test_real_timeout_still_timeout_error():
    async def main():
        async def slow():
            await asyncio.sleep(60)

        with pytest.raises(TimeoutError):
            await bounded_await(slow(), 0.05)

    asyncio.run(main())
