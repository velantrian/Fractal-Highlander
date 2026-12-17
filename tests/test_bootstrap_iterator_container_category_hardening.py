"""Bootstrap iterator/container/descriptor category hardening.

Probes (2026-12-16): ensure_graphiti_ready attested a generator,
async generator, list/itertools iterator, deque, array, ChainMap,
mappingproxy, re Pattern/Match, StringIO/BytesIO, Enum member,
weakref, lock, code/cell objects and classmethod/staticmethod/
property descriptors as the ready graph -- none of them can run
memory operations, so callers would proceed against a non-graph.
"""
import array
import asyncio
import collections
import enum
import io
import itertools
import re
import threading
import types
import weakref
from types import SimpleNamespace as NS

import pytest

from core import bootstrap


def _client_returning(value):
    class _Client:
        async def ensure_ready(self):
            return value

    return _Client()


class _Colour(enum.Enum):
    RED = 1


class _Target:
    pass


async def _agen():
    yield 1


def _values():
    target = _Target()
    return [
        (x for x in [1]),
        _agen(),
        iter([1]),
        itertools.count(),
        collections.deque([1]),
        array.array("i", [1]),
        collections.ChainMap({"a": 1}),
        types.MappingProxyType({"a": 1}),
        re.compile("x"),
        re.match("x", "x"),
        io.StringIO("x"),
        io.BytesIO(b"x"),
        _Colour.RED,
        weakref.ref(target),
        threading.Lock(),
        threading.RLock(),
        compile("1", "<s>", "eval"),
        (lambda x: lambda: x)(1).__closure__[0],
        classmethod(lambda cls: 1),
        staticmethod(lambda: 1),
        property(lambda self: 1),
    ]


@pytest.mark.parametrize("value", _values())
@pytest.mark.asyncio
async def test_bootstrap_iterator_container_category_is_not_ready(
    monkeypatch, value
):
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(value)
    )
    with pytest.raises(RuntimeError, match="did not become ready"):
        await bootstrap.ensure_graphiti_ready()


@pytest.mark.asyncio
async def test_bootstrap_rejected_generator_is_closed(monkeypatch):
    gen = (x for x in [1, 2])
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(gen)
    )
    with pytest.raises(RuntimeError, match="did not become ready"):
        await bootstrap.ensure_graphiti_ready()
    assert list(gen) == []  # closed, not left dangling


@pytest.mark.asyncio
async def test_bootstrap_rejected_async_generator_is_closed(monkeypatch):
    agen = _agen()
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(agen)
    )
    with pytest.raises(RuntimeError, match="did not become ready"):
        await bootstrap.ensure_graphiti_ready()
    with pytest.raises(StopAsyncIteration):
        await agen.__anext__()


@pytest.mark.asyncio
async def test_bootstrap_ordinary_graph_object_still_passes(monkeypatch):
    graph = NS(driver=object())
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(graph)
    )
    assert await bootstrap.ensure_graphiti_ready() is graph


@pytest.mark.asyncio
async def test_bootstrap_iterable_graph_object_still_passes(monkeypatch):
    # Iterable (but not an Iterator/container) is not disqualifying:
    # a store wrapper may legitimately support iteration over nodes.
    class _Graph:
        def __iter__(self):
            return iter([])

    graph = _Graph()
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(graph)
    )
    assert await bootstrap.ensure_graphiti_ready() is graph
