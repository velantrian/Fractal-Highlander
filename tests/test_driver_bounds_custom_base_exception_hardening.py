"""Custom BaseException subclasses must not bypass driver_bounds.

Probe 2026-12-17 (twice identical): only KeyboardInterrupt/SystemExit/
GeneratorExit were converted inside bounded_await. A driver raising any
other BaseException subclass (or a done Future carrying one, or a custom
__await__ raising one) propagated verbatim with its secret-carrying
message, bypassing every caller's ``except Exception`` -- the same
process-death/forgery channel the named three were converted for.
A hostile metaclass ``__name__`` descriptor raising a BaseException
also escaped safe_type_name (it caught only Exception), defeating the
conversion even for KeyboardInterrupt. Both are closed at the root:
non-Exception, non-CancelledError BaseExceptions become a plain
RuntimeError, and safe_type_name never raises.
"""
import asyncio

import pytest

from core.driver_bounds import bounded_await
from core.text_utils import safe_type_name

SECRET = "SECRET-custom-base-exception"


class Evil(BaseException):
    pass


class Meta(type):
    @property
    def __name__(cls):
        raise Evil(SECRET)


class HostileKeyboardInterrupt(KeyboardInterrupt, metaclass=Meta):
    pass


def test_driver_custom_base_exception_converted():
    async def main():
        async def boom():
            raise Evil(SECRET)

        with pytest.raises(RuntimeError) as caught:
            await bounded_await(boom(), 5)
        assert SECRET not in str(caught.value)
        assert "Evil" in str(caught.value)

    asyncio.run(main())


def test_done_future_custom_base_exception_converted():
    async def main():
        future = asyncio.get_running_loop().create_future()
        future.set_exception(Evil(SECRET))
        with pytest.raises(RuntimeError) as caught:
            await bounded_await(future, 5)
        assert SECRET not in str(caught.value)

    asyncio.run(main())


def test_custom_await_custom_base_exception_converted():
    class Aw:
        def __await__(self):
            raise Evil(SECRET)
            yield

    async def main():
        with pytest.raises(RuntimeError) as caught:
            await bounded_await(Aw(), 5)
        assert SECRET not in str(caught.value)

    asyncio.run(main())


def test_hostile_name_keyboard_interrupt_still_converted():
    async def main():
        async def boom():
            raise HostileKeyboardInterrupt(SECRET)

        with pytest.raises(RuntimeError) as caught:
            await bounded_await(boom(), 5)
        assert SECRET not in str(caught.value)

    asyncio.run(main())


def test_safe_type_name_never_raises_base_exception():
    assert safe_type_name(HostileKeyboardInterrupt(SECRET)) == "object"
    assert safe_type_name(Evil(SECRET)) == "Evil"


def test_honest_paths_unchanged():
    async def main():
        async def ok():
            return 42

        assert await bounded_await(ok(), 5) == 42

        async def honest():
            raise ValueError("driver said no")

        with pytest.raises(ValueError, match="driver said no"):
            await bounded_await(honest(), 5)

        async def self_cancel():
            raise asyncio.CancelledError()

        with pytest.raises(RuntimeError, match="driver call cancelled"):
            await bounded_await(self_cancel(), 5)

    asyncio.run(main())


def test_outer_cancellation_and_timeout_unchanged():
    async def main():
        async def slow():
            await asyncio.sleep(60)

        task = asyncio.ensure_future(bounded_await(slow(), 30))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        with pytest.raises(TimeoutError):
            await bounded_await(slow(), 0.05)

    asyncio.run(main())
