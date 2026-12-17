"""Bootstrap sync/callable/socket/value category hardening.

Probes (2026-12-16): ensure_graphiti_ready already rejected locks,
functions and IO streams as the ready graph, but attested the same
categories in other spellings -- threading Event/Condition/Semaphore/
Barrier and Thread itself, queue.Queue, functools.partial and operator
getter/methodcaller helpers, an lru_cache wrapper, cached_property, a
raw socket, and scalar value objects (Random, hash, IP address) --
handing callers a non-graph to run memory operations against.
"""
import asyncio
import functools
import hashlib
import ipaddress
import operator
import queue
import random
import socket
import threading
from types import SimpleNamespace as NS

import pytest

from core import bootstrap


def _client_returning(value):
    class _Client:
        async def ensure_ready(self):
            return value

    return _Client()


def _values():
    sock = socket.socket()
    return [
        threading.Event(),
        threading.Condition(),
        threading.Semaphore(),
        threading.BoundedSemaphore(),
        threading.Barrier(1),
        threading.Thread(),
        queue.Queue(),
        queue.PriorityQueue(),
        queue.LifoQueue(),
        queue.SimpleQueue(),
        functools.partial(len),
        operator.itemgetter(0),
        operator.attrgetter("x"),
        operator.methodcaller("x"),
        functools.lru_cache()(lambda x: x),
        functools.cached_property(lambda self: 1),
        sock,
        random.Random(),
        hashlib.sha256(),
        ipaddress.ip_address("127.0.0.1"),
        ipaddress.ip_network("127.0.0.0/8"),
    ]


@pytest.mark.parametrize("value", _values(), ids=lambda v: type(v).__name__)
@pytest.mark.asyncio
async def test_bootstrap_sync_callable_category_is_not_ready(monkeypatch, value):
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(value)
    )
    try:
        with pytest.raises(RuntimeError, match="did not become ready"):
            await bootstrap.ensure_graphiti_ready()
    finally:
        if isinstance(value, socket.socket):
            value.close()


@pytest.mark.asyncio
async def test_bootstrap_asyncio_sync_primitives_are_not_ready(monkeypatch):
    for value in (asyncio.Lock(), asyncio.Event(), asyncio.Semaphore(),
                  asyncio.Condition()):
        monkeypatch.setattr(
            bootstrap, "get_graphiti_client",
            lambda v=value: _client_returning(v),
        )
        with pytest.raises(RuntimeError, match="did not become ready"):
            await bootstrap.ensure_graphiti_ready()


@pytest.mark.asyncio
async def test_bootstrap_ordinary_iterable_graph_still_passes(monkeypatch):
    class _Graph:
        def __iter__(self):
            return iter(())

    graph = _Graph()
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(graph)
    )
    assert await bootstrap.ensure_graphiti_ready() is graph


@pytest.mark.asyncio
async def test_bootstrap_plain_namespace_graph_still_passes(monkeypatch):
    graph = NS(driver=object())
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(graph)
    )
    assert await bootstrap.ensure_graphiti_ready() is graph
