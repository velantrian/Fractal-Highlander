"""Authorship/identity driver calls must actually be time-bounded.

Probed 2026-12-16: authorship ``ensure_ready`` was unbounded and its
query used ``asyncio.wait_for``; identity used ``wait_for`` for both
steps. A driver swallowing ``CancelledError`` hung the caller forever
(identity query while holding ``_ENSURE_LOCK``, blocking every later
ensure) or returned after the budget and attested the AUTHORED edge /
linked identity as if it had answered in time. Both modules now use
``core.driver_bounds.bounded_await``; the abandoned call is discarded,
never attested, and outer cancellation still propagates.
"""
import asyncio
import time
from types import SimpleNamespace

import pytest

from core import authorship, identity

_AUTH_OK = SimpleNamespace(records=[{"uuid": "ep-1"}])
_ID_OK = SimpleNamespace(
    records=[{"other_users": 0, "other_persons": 0, "uuid": "u-1"}])


async def _forge(result):
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        return result


async def _hang_bounded(result):
    # Swallows cancellation a bounded number of times so the
    # abandoned task still ends and loop shutdown is not delayed.
    for _ in range(20):
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            continue
    return result


async def _ret(value):
    return value


def _install_auth(monkeypatch, ensure_fn, query_fn=None):
    driver = SimpleNamespace(
        execute_query=lambda *a, **k: (query_fn or (lambda: _ret(_AUTH_OK)))())
    monkeypatch.setattr(
        authorship, "get_graphiti_client",
        lambda: SimpleNamespace(
            ensure_ready=lambda: ensure_fn(driver)))
    monkeypatch.setattr(authorship, "_QUERY_TIMEOUT_SECONDS", 0.2)


def _install_id(monkeypatch, ensure_fn, query_fn=None):
    driver = SimpleNamespace(
        execute_query=lambda *a, **k: (query_fn or (lambda: _ret(_ID_OK)))())
    monkeypatch.setattr(
        identity, "get_graphiti_client",
        lambda: SimpleNamespace(
            ensure_ready=lambda: ensure_fn(driver)))
    monkeypatch.setattr(identity, "_QUERY_TIMEOUT_SECONDS", 0.2)


def test_authorship_query_forge_cannot_attest_edge(monkeypatch):
    _install_auth(monkeypatch,
                  lambda d: _ret(SimpleNamespace(driver=d)),
                  lambda: _forge(_AUTH_OK))
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="unknown"):
        asyncio.run(authorship.attach_author("ep-1", "owner"))
    assert time.monotonic() - start < 2


def test_authorship_query_hang_is_bounded(monkeypatch):
    _install_auth(monkeypatch,
                  lambda d: _ret(SimpleNamespace(driver=d)),
                  lambda: _hang_bounded(_AUTH_OK))
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="unknown"):
        asyncio.run(authorship.attach_author("ep-1", "owner"))
    assert time.monotonic() - start < 2


def test_authorship_ensure_forge_and_hang_are_bounded(monkeypatch):
    for fn in (_forge, _hang_bounded):
        _install_auth(
            monkeypatch,
            lambda d, fn=fn: fn(SimpleNamespace(driver=d)))
        start = time.monotonic()
        with pytest.raises(TimeoutError, match="not attempted"):
            asyncio.run(authorship.attach_author("ep-1", "owner"))
        assert time.monotonic() - start < 2


def test_identity_ensure_forge_cannot_attest_link(monkeypatch):
    _install_id(monkeypatch,
                lambda d: _forge(SimpleNamespace(driver=d)))
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="identity link timed out"):
        asyncio.run(identity.ensure_user_identity_entity(
            "velan", "Велан", group_id="personal"))
    assert time.monotonic() - start < 2


def test_identity_query_forge_cannot_attest_link(monkeypatch):
    _install_id(monkeypatch,
                lambda d: _ret(SimpleNamespace(driver=d)),
                lambda: _forge(_ID_OK))
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="identity link timed out"):
        asyncio.run(identity.ensure_user_identity_entity(
            "velan", "Велан", group_id="personal"))
    assert time.monotonic() - start < 2


def test_identity_query_hang_releases_ensure_lock(monkeypatch):
    _install_id(monkeypatch,
                lambda d: _ret(SimpleNamespace(driver=d)),
                lambda: _hang_bounded(_ID_OK))

    async def scenario():
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            await identity.ensure_user_identity_entity(
                "velan", "Велан", group_id="personal")
        assert time.monotonic() - start < 2
        # The lock must be free again: an honest ensure succeeds.
        _install_id(monkeypatch,
                    lambda d: _ret(SimpleNamespace(driver=d)))
        out = await identity.ensure_user_identity_entity(
            "velan", "Велан", group_id="personal")
        assert out["linked"] is True and out["entity_uuid"] == "u-1"

    asyncio.run(scenario())


def test_honest_paths_and_outer_cancel_still_work(monkeypatch):
    _install_auth(monkeypatch, lambda d: _ret(SimpleNamespace(driver=d)))
    asyncio.run(authorship.attach_author("ep-1", "owner"))
    _install_id(monkeypatch, lambda d: _ret(SimpleNamespace(driver=d)))
    out = asyncio.run(identity.ensure_user_identity_entity(
        "velan", "Велан", group_id="personal"))
    assert out["linked"] is True

    async def slow_query(*a, **k):
        await asyncio.sleep(10)
        return _AUTH_OK

    driver = SimpleNamespace(execute_query=slow_query)
    monkeypatch.setattr(
        authorship, "get_graphiti_client",
        lambda: SimpleNamespace(
            ensure_ready=lambda: _ret(SimpleNamespace(driver=driver))))
    monkeypatch.setattr(authorship, "_QUERY_TIMEOUT_SECONDS", 5)

    async def cancelled():
        task = asyncio.ensure_future(
            authorship.attach_author("ep-1", "owner"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancelled())
