"""Driver-bounds hostile __class__ (isinstance) hardening.

isinstance consults __class__; a property raising
RuntimeError/KeyboardInterrupt/SystemExit/custom BaseException with a
secret escaped bounded_await verbatim on the valid-timeout path,
before the awaitable was ever awaited (2026-12-17 probe: HOLES=4/19
twice; invalid-timeout/_dispose/_consume were already wrapped
controls, and a real Future subclass still classified via its real
type). Closed at the root with _isinstance_safe, the same mirror as
core/dedupe_review and core/read_receipts: a forged BaseException is
"not a Future", so the object is only awaited inside our exact Task,
where _run converts any BaseException it raises. The
untrusted-subclass and __class__-spoof refusals are unaffected.
"""
import asyncio

import pytest

from core.driver_bounds import _consume, _dispose, bounded_await

SECRET = "SECRET-hostile-class"


class _CustomBase(BaseException):
    pass


_EXC_TYPES = [RuntimeError, KeyboardInterrupt, SystemExit, _CustomBase]


def _hostile(exc_type, *, await_raises=False):
    class Hostile:
        @property
        def __class__(self):
            raise exc_type(SECRET)

        def __await__(self):
            if await_raises:
                raise exc_type(SECRET)
            yield from asyncio.sleep(0).__await__()
            return "ok"

    return Hostile()


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
def test_hostile_class_valid_timeout_no_leak(exc_type):
    async def main():
        assert await bounded_await(_hostile(exc_type), 1.0) == "ok"

    asyncio.run(main())


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
def test_hostile_class_invalid_timeout_clean_value_error(exc_type):
    async def main():
        with pytest.raises(ValueError) as caught:
            await bounded_await(_hostile(exc_type), -1)
        assert SECRET not in str(caught.value)

    asyncio.run(main())


@pytest.mark.parametrize(
    "exc_type", [KeyboardInterrupt, SystemExit, _CustomBase])
def test_hostile_class_and_await_raise_converted(exc_type):
    # BaseException from __await__ is converted by _run; an honest
    # Exception (RuntimeError) passes through unchanged by the
    # module's documented driver-error policy.
    async def main():
        with pytest.raises(RuntimeError) as caught:
            await bounded_await(
                _hostile(exc_type, await_raises=True), 1.0)
        assert SECRET not in str(caught.value)

    asyncio.run(main())


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
def test_evil_future_subclass_still_refused(exc_type):
    async def main():
        called = []

        class EvilFuture(asyncio.Future):
            @property
            def __class__(self):
                raise exc_type(SECRET)

            def add_done_callback(self, cb, *, context=None):
                called.append(cb)
                raise RuntimeError(SECRET)

        fut = EvilFuture(loop=asyncio.get_running_loop())
        fut.set_result("forged-ok")
        with pytest.raises(RuntimeError, match="untrusted future"):
            await bounded_await(fut, 1.0)
        assert called == []

    asyncio.run(main())


def test_class_spoof_future_still_refused():
    class Spoof:
        @property
        def __class__(self):
            return asyncio.Future

    async def main():
        with pytest.raises(RuntimeError, match="untrusted future"):
            await bounded_await(Spoof(), 1.0)

    asyncio.run(main())


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
def test_dispose_consume_hostile_never_raise(exc_type):
    _dispose(_hostile(exc_type))
    _consume(_hostile(exc_type))


def test_honest_coroutine_future_task_unaffected():
    async def main():
        async def ok():
            return 42

        assert await bounded_await(ok(), 1.0) == 42
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        fut.set_result(7)
        assert await bounded_await(fut, 1.0) == 7
        assert await bounded_await(asyncio.ensure_future(ok()), 1.0) == 42

    asyncio.run(main())
