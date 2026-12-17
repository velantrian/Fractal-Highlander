"""bootstrap ready-gate must not consult a hostile __class__.

isinstance(ready, _NOT_A_GRAPH) / inspect.isawaitable(ready) consult
obj.__class__: a raising __class__ property leaked raw driver text
(bolt URI with credentials) past the type-only error contract, and a
dead weakref.proxy raised ReferenceError instead of the honest
"did not become ready". Category must come from the real type.
"""
import asyncio
import weakref

import pytest

import core.bootstrap as bootstrap


def _run(monkeypatch, ready):
    async def fake():
        return ready

    class Client:
        def ensure_ready(self):
            return fake()

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: Client())
    return asyncio.run(bootstrap.ensure_graphiti_ready())


def test_evil_class_property_fails_closed_type_only(monkeypatch):
    class Evil:
        @property
        def __class__(self):
            raise RuntimeError("bolt://user:SECRET@host")

    with pytest.raises(RuntimeError, match="did not become ready") as exc:
        _run(monkeypatch, Evil())
    assert "SECRET" not in str(exc.value)


def test_dead_weakref_proxy_fails_closed(monkeypatch):
    class Graph:
        pass

    graph = Graph()
    dead = weakref.proxy(graph)
    del graph
    with pytest.raises(RuntimeError, match="did not become ready"):
        _run(monkeypatch, dead)


def test_live_weakref_proxy_is_not_the_graph(monkeypatch):
    class Graph:
        pass

    graph = Graph()
    with pytest.raises(RuntimeError, match="did not become ready"):
        _run(monkeypatch, weakref.proxy(graph))


def test_honest_graph_object_still_ready(monkeypatch):
    class Graph:
        pass

    graph = Graph()
    assert _run(monkeypatch, graph) is graph


def test_nested_coroutine_still_refused_and_closed(monkeypatch):
    async def inner():
        return 1

    with pytest.raises(RuntimeError, match="did not become ready"):
        _run(monkeypatch, inner())
