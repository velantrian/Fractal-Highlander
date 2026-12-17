"""Identity sync driver-surface BaseException mirror (2026-12-17 probe).

Inline argument evaluation let get_graphiti_client()/ensure_ready()/
graphiti.driver/execute_query() raise KeyboardInterrupt/SystemExit/
custom BaseException verbatim with the secret-bearing message, a forged
sync CancelledError masquerade as outer cancellation, and a sync
TimeoutError masquerade as budget expiry though no call was attempted;
_record_field/_validated_link_facts likewise caught only Exception from
sync record.get / result.records. 13/14 hostile probe cases leaked.
Sync surfaces have no await point, so every raise there is driver code:
sanitised RuntimeError (redacted detail for honest Exceptions,
type-only otherwise), LookupError for malformed attestation reads.
Genuine outer cancellation and honest success are unchanged.
"""
import asyncio

import pytest

import core.identity as ident

SECRET = "bolt://neo4j:hunter2secret@host"


class _Boom(BaseException):
    pass


def _exc(kind):
    return {
        "ki": KeyboardInterrupt(SECRET),
        "se": SystemExit(SECRET),
        "boom": _Boom(SECRET),
        "timeout": TimeoutError(SECRET),
        "cancel": asyncio.CancelledError(SECRET),
    }[kind]


class _Rec:
    def __init__(self, exc=None):
        self._exc = exc

    def get(self, key):
        if self._exc is not None:
            raise self._exc
        return {"other_users": 0, "other_persons": 0,
                "uuid": "abc-123"}[key]


class _Res:
    def __init__(self, rec=None, exc=None):
        self._rec = rec if rec is not None else _Rec()
        self._exc = exc

    @property
    def records(self):
        if self._exc is not None:
            raise self._exc
        return [self._rec]


class _Driver:
    def __init__(self, mode, kind):
        self._mode, self._kind = mode, kind

    def execute_query(self, *args, **kwargs):
        if self._mode == "query_sync":
            raise _exc(self._kind)
        mode, kind = self._mode, self._kind

        async def go():
            if mode == "rec_get":
                return _Res(_Rec(_exc(kind)))
            if mode == "records":
                return _Res(exc=_exc(kind))
            return _Res()

        return go()


class _Client:
    def __init__(self, mode, kind):
        self._mode, self._kind = mode, kind

    @property
    def driver(self):
        if self._mode == "driver_prop":
            raise _exc(self._kind)
        return _Driver(self._mode, self._kind)

    def ensure_ready(self):
        if self._mode == "ready_sync":
            raise _exc(self._kind)

        async def go():
            return self

        return go()


def _run(monkeypatch, mode, kind="boom"):
    if mode == "factory":
        def factory():
            raise _exc(kind)
        monkeypatch.setattr(ident, "get_graphiti_client", factory)
    else:
        monkeypatch.setattr(
            ident, "get_graphiti_client",
            lambda: _Client(mode, kind))
    return asyncio.run(ident.ensure_user_identity_entity(
        "user1", "Velan", group_id="personal"))


@pytest.mark.parametrize("kind", ["ki", "se", "boom", "timeout", "cancel"])
@pytest.mark.parametrize(
    "mode", ["factory", "ready_sync", "driver_prop", "query_sync"])
def test_sync_driver_surface_sanitised(monkeypatch, mode, kind):
    with pytest.raises(RuntimeError) as caught:
        _run(monkeypatch, mode, kind)
    assert SECRET not in str(caught.value)
    assert "hunter2secret" not in str(caught.value)
    # A sync TimeoutError/CancelledError is driver code, never budget
    # expiry or outer cancellation.
    assert "timed out" not in str(caught.value)


@pytest.mark.parametrize("kind", ["ki", "se", "boom", "cancel"])
@pytest.mark.parametrize("mode", ["rec_get", "records"])
def test_sync_attestation_read_sanitised(monkeypatch, mode, kind):
    with pytest.raises(LookupError) as caught:
        _run(monkeypatch, mode, kind)
    assert SECRET not in str(caught.value)


def test_honest_sync_exception_keeps_redacted_detail(monkeypatch):
    class _Bad:
        def ensure_ready(self):
            raise RuntimeError(SECRET)

    monkeypatch.setattr(ident, "get_graphiti_client", lambda: _Bad())
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(ident.ensure_user_identity_entity(
            "user1", "Velan", group_id="personal"))
    assert "hunter2secret" not in str(caught.value)
    assert "[redacted]" in str(caught.value)


def test_hostile_str_does_not_replace_sanitised_failure(monkeypatch):
    class _EvilStr(RuntimeError):
        def __str__(self):
            raise _Boom(SECRET)

    class _Bad:
        def ensure_ready(self):
            raise _EvilStr()

    monkeypatch.setattr(ident, "get_graphiti_client", lambda: _Bad())
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(ident.ensure_user_identity_entity(
            "user1", "Velan", group_id="personal"))
    assert SECRET not in str(caught.value)


def test_honest_success_unchanged(monkeypatch):
    result = _run(monkeypatch, "ok")
    assert result["linked"] is True
    assert result["entity_uuid"] == "abc-123"
