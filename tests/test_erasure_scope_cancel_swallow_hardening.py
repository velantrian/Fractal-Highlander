"""Erasure-scope driver/extractor calls must actually be bounded.

Probed 2026-12-16: ``_execute`` used ``asyncio.wait_for`` -- a driver
swallowing ``CancelledError`` attested FORGED after the 0.2s budget
and LATE after 1.0s as scope rows, and a driver-raised TimeoutError
masqueraded as budget expiry. The rebuild extractor had the same
pattern: late forged candidates could clear (reopen) an edge on
re-derivation evidence that never arrived in time. Both now use
``core.driver_bounds.bounded_await``; abandoned calls are discarded,
never attested, outer cancellation still propagates.
"""
import asyncio
import time
from types import SimpleNamespace

import pytest

from core import erasure_scope as es


async def _forge():
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        return "FORGED"


async def _hang_bounded():
    for _ in range(20):
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            continue
    return "LATE"


async def _ok():
    return "ok"


def _graphiti(fn):
    return SimpleNamespace(
        driver=SimpleNamespace(execute_query=lambda q, **kw: fn()))


@pytest.mark.parametrize("fn", [_forge, _hang_bounded])
def test_execute_forge_and_late_never_attest(fn, monkeypatch):
    monkeypatch.setattr(es, "_DRIVER_TIMEOUT", 0.2)
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        asyncio.run(es._execute(_graphiti(fn), "q"))
    assert time.monotonic() - start < 2


def test_driver_timeout_error_does_not_masquerade(monkeypatch):
    monkeypatch.setattr(es, "_DRIVER_TIMEOUT", 5.0)

    async def boom():
        raise TimeoutError("bolt://user:secret@host")

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(es._execute(_graphiti(boom), "q"))
    assert "timed out" not in str(caught.value)
    assert "secret" not in str(caught.value)


def test_honest_path_still_works(monkeypatch):
    monkeypatch.setattr(es, "_DRIVER_TIMEOUT", 1.0)
    assert asyncio.run(es._execute(_graphiti(_ok), "q")) == "ok"


def test_outer_cancel_still_propagates(monkeypatch):
    monkeypatch.setattr(es, "_DRIVER_TIMEOUT", 5.0)

    async def scenario():
        task = asyncio.ensure_future(es._execute(_graphiti(_hang_bounded), "q"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
