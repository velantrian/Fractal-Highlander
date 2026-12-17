"""Planted module globals must not attest in core.driver_bounds.

Probe hidden_files/driver-bounds-planted-globals-probe-2026-12-17-1110.py:
HOLES=32/36 on pre-fix (controls clean) -> 0/36. Every helper, cap and
builtin bounded_await consulted was a plain module global, so a planted
asyncio/math/types/safe_type_name/_MAX_TIMEOUT_SECONDS, a forged
_dispose/_consume/_isinstance_safe, or a planted float/type/ValueError
in the module dict attested a forged success (999 for 42) or timeout,
accepted an absurd budget, refused an honest call, leaked the awaitable
un-closed, or escaped as KeyboardInterrupt carrying a secret. Closed at
the root: each function captures the exact references it needs as
default arguments at import time and consults only those.
"""
import asyncio

import pytest

import core.driver_bounds as db
from core.driver_bounds import bounded_await

SECRET = "planted-globals-secret-7f3a"


class _Fake:
    """Delegates to the real module, overrides selected attributes."""

    def __init__(self, real, **overrides):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_over", overrides)

    def __getattr__(self, name):
        over = object.__getattribute__(self, "_over")
        if name in over:
            return over[name]
        return getattr(object.__getattribute__(self, "_real"), name)


def _raiser(exc):
    def _raise(*args, **kwargs):
        raise exc
    return _raise


class _CmpRaise:
    def __le__(self, other):
        raise KeyboardInterrupt(SECRET)

    __ge__ = __lt__ = __gt__ = __le__


async def _ok():
    return 42


async def _sleep():
    await asyncio.sleep(10)
    return 42


async def _driver_ki():
    raise KeyboardInterrupt(SECRET)


class _EvilFuture(asyncio.Future):
    pass


def test_control_honest_paths():
    async def main():
        assert await bounded_await(_ok(), 1.0) == 42
        coro = _ok()
        with pytest.raises(ValueError):
            await bounded_await(coro, 0)
        assert coro.cr_frame is None  # disposed, not leaked
        with pytest.raises(TimeoutError):
            await bounded_await(_sleep(), 0.05)
        with pytest.raises(RuntimeError) as caught:
            await bounded_await(_driver_ki(), 1.0)
        assert SECRET not in str(caught.value)

    asyncio.run(main())


@pytest.mark.parametrize("cap", [1e308, 0.0, "x", _CmpRaise()])
def test_planted_cap_attests_nothing(monkeypatch, cap):
    monkeypatch.setattr(db, "_MAX_TIMEOUT_SECONDS", cap)

    async def main():
        assert await bounded_await(_ok(), 1.0) == 42
        coro = _ok()
        with pytest.raises(ValueError):
            await bounded_await(coro, 1e9)  # absurd budget still refused
        coro.close()

    asyncio.run(main())


def test_planted_math_types_safe_name(monkeypatch):
    monkeypatch.setattr(
        db, "math",
        _Fake(db.math, isfinite=_raiser(KeyboardInterrupt(SECRET))))
    monkeypatch.setattr(
        db, "types", _Fake(db.types, CoroutineType=str, GeneratorType=str))
    monkeypatch.setattr(db, "safe_type_name", lambda exc: SECRET)

    async def main():
        assert await bounded_await(_ok(), 1.0) == 42
        coro = _ok()
        with pytest.raises(ValueError):
            await bounded_await(coro, 0)
        assert coro.cr_frame is None  # real close, not the planted types
        with pytest.raises(RuntimeError) as caught:
            await bounded_await(_driver_ki(), 1.0)
        assert SECRET not in str(caught.value)

    asyncio.run(main())


def test_planted_asyncio_forged_success_refused(monkeypatch):
    def forged_ensure(coro):
        coro.close()
        fut = asyncio.get_running_loop().create_future()
        fut.set_result(999)
        return fut

    monkeypatch.setattr(
        db, "asyncio",
        _Fake(db.asyncio, ensure_future=forged_ensure,
              current_task=_raiser(KeyboardInterrupt(SECRET)),
              wait=_raiser(KeyboardInterrupt(SECRET)), Future=object))

    async def main():
        assert await bounded_await(_ok(), 1.0) == 42  # never the forged 999

    asyncio.run(main())


def test_planted_helpers_attest_nothing(monkeypatch):
    monkeypatch.setattr(db, "_isinstance_safe", lambda v, t: False)
    monkeypatch.setattr(db, "_dispose", _raiser(KeyboardInterrupt(SECRET)))
    monkeypatch.setattr(db, "_consume", _raiser(KeyboardInterrupt(SECRET)))

    async def main():
        assert await bounded_await(_ok(), 1.0) == 42
        fut = _EvilFuture()
        fut.set_result(42)
        with pytest.raises(RuntimeError):
            await bounded_await(fut, 1.0)  # subclass still refused
        coro = _ok()
        with pytest.raises(ValueError):
            await bounded_await(coro, 0)
        assert coro.cr_frame is None
        with pytest.raises(TimeoutError):
            await bounded_await(_sleep(), 0.05)

    asyncio.run(main())


def test_planted_builtins_and_exception_classes(monkeypatch):
    monkeypatch.setattr(db, "isinstance",
                        _raiser(KeyboardInterrupt(SECRET)), raising=False)
    monkeypatch.setattr(db, "type", lambda v: str, raising=False)
    monkeypatch.setattr(db, "float", lambda v: 0.0001, raising=False)
    monkeypatch.setattr(db, "min",
                        _raiser(KeyboardInterrupt(SECRET)), raising=False)
    monkeypatch.setattr(db, "ValueError",
                        type("FakeValueError", (Exception,), {}),
                        raising=False)
    monkeypatch.setattr(db, "TimeoutError",
                        type("FakeTimeoutError", (Exception,), {}),
                        raising=False)
    monkeypatch.setattr(db, "OverflowError", str, raising=False)
    monkeypatch.setattr(db, "Exception", str, raising=False)
    monkeypatch.setattr(db, "BaseException", str, raising=False)

    async def main():
        # Real float/type: the honest 1.0 budget is honoured as-is.
        assert await bounded_await(_ok(), 1.0) == 42
        coro = _ok()
        with pytest.raises(ValueError):  # the real ValueError
            await bounded_await(coro, 10 ** 400)
        coro.close()
        with pytest.raises(TimeoutError):  # the real TimeoutError
            await bounded_await(_sleep(), 0.05)
        with pytest.raises(RuntimeError) as caught:
            await bounded_await(_driver_ki(), 1.0)
        assert SECRET not in str(caught.value)

    asyncio.run(main())
