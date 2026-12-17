"""Embeddings sync surface must not leak forged BaseExceptions.

Probed 2026-12-17 (HOLES=10/11): bounded_await only converts
BaseException raised inside the awaitable, so a hostile client
``__bool__``/``embeddings`` property, a sync ``create(...)`` raise
(KeyboardInterrupt/SystemExit/custom/CancelledError verbatim with
its secret), hostile ``resp.data``/``item.index``/``item.embedding``
properties and a hostile ``status_code`` property on the provider
error all escaped ``_fetch_embeddings`` instead of yielding None
per text. Honest vectors and genuine outer cancellation unchanged.
"""
import asyncio

import pytest

from core import embeddings as E

SECRET = "SECRET-EMB-MARKER"


class _Boom(BaseException):
    pass


_FORGED = [
    KeyboardInterrupt(SECRET),
    SystemExit(SECRET),
    _Boom(SECRET),
    TimeoutError(SECRET),
    asyncio.CancelledError(SECRET),
]


def _client_with(create):
    emb = type("Emb", (), {"create": staticmethod(create)})()
    return type("Cl", (), {"embeddings": emb})()


def _fetch(monkeypatch, client, texts=("a", "b")):
    monkeypatch.setattr(E, "get_async_client", lambda: client)
    return asyncio.run(E._fetch_embeddings(list(texts), "m"))


@pytest.mark.parametrize("exc", _FORGED,
                         ids=[type(e).__name__ for e in _FORGED])
def test_sync_create_forged_baseexception_yields_none(monkeypatch, caplog, exc):
    def create(input, model):
        raise exc

    assert _fetch(monkeypatch, _client_with(create)) == [None, None]
    assert SECRET not in caplog.text


def test_hostile_client_bool_yields_none(monkeypatch):
    class Client:
        def __bool__(self):
            raise KeyboardInterrupt(SECRET)

    assert _fetch(monkeypatch, Client()) == [None, None]


def test_hostile_embeddings_property_yields_none(monkeypatch, caplog):
    class Client:
        @property
        def embeddings(self):
            raise SystemExit(SECRET)

    assert _fetch(monkeypatch, Client()) == [None, None]
    assert SECRET not in caplog.text


def test_hostile_resp_data_yields_none(monkeypatch, caplog):
    class Resp:
        @property
        def data(self):
            raise KeyboardInterrupt(SECRET)

    async def create(input, model):
        return Resp()

    assert _fetch(monkeypatch, _client_with(create)) == [None, None]
    assert SECRET not in caplog.text


def test_hostile_item_index_skips_only_that_item(monkeypatch):
    class Bad:
        @property
        def index(self):
            raise _Boom(SECRET)

        embedding = [9.0, 9.0]

    class Good:
        index = 1
        embedding = [0.1, 0.2]

    async def create(input, model):
        return type("R", (), {"data": [Bad(), Good()]})()

    assert _fetch(monkeypatch, _client_with(create)) == [None, [0.1, 0.2]]


def test_hostile_item_embedding_yields_none_for_item(monkeypatch):
    class Bad:
        index = 0

        @property
        def embedding(self):
            raise KeyboardInterrupt(SECRET)

    async def create(input, model):
        return type("R", (), {"data": [Bad()]})()

    assert _fetch(monkeypatch, _client_with(create)) == [None, None]


def test_hostile_status_code_property_yields_none(monkeypatch, caplog):
    class ProviderError(Exception):
        @property
        def status_code(self):
            raise KeyboardInterrupt(SECRET)

    async def create(input, model):
        raise ProviderError("x")

    assert _fetch(monkeypatch, _client_with(create)) == [None, None]
    assert SECRET not in caplog.text


def test_honest_vectors_unchanged(monkeypatch):
    class Item:
        index = 0
        embedding = [0.1, 0.2]

    async def create(input, model):
        return type("R", (), {"data": [Item()]})()

    assert _fetch(monkeypatch, _client_with(create)) == [[0.1, 0.2], None]


def test_genuine_outer_cancellation_still_propagates(monkeypatch):
    async def create(input, model):
        await asyncio.sleep(60)

    monkeypatch.setattr(
        E, "get_async_client", lambda: _client_with(create))

    async def run():
        task = asyncio.ensure_future(E._fetch_embeddings(["a"], "m"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
