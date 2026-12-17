"""Bootstrap multiprocessing-spelling category hardening.

Probes (2026-12-16): ensure_graphiti_ready already rejected locks,
events, semaphores, conditions, barriers and queues in their threading,
asyncio and queue spellings, plus a multiprocessing.Process -- but
attested the same categories in their multiprocessing spellings
(sync primitives, queues, shared values, a Pipe connection, a Pool),
and type/descriptor proxies (a UnionType, a DynamicClassAttribute, a
super proxy, a weakref.finalize) -- handing callers sync machinery or
a proxy to run memory operations against instead of a graph.
"""
import multiprocessing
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


class _Graph:
    pass


@pytest.mark.asyncio
async def test_bootstrap_multiprocessing_machinery_is_not_ready(monkeypatch):
    pool = multiprocessing.Pool(1)
    pipe_end, pipe_peer = multiprocessing.Pipe()
    graph = _Graph()
    values = [
        multiprocessing.Lock(),
        multiprocessing.RLock(),
        multiprocessing.Event(),
        multiprocessing.Semaphore(),
        multiprocessing.BoundedSemaphore(),
        multiprocessing.Condition(),
        multiprocessing.Barrier(1),
        multiprocessing.Queue(),
        multiprocessing.SimpleQueue(),
        multiprocessing.JoinableQueue(),
        multiprocessing.Value("i", 0),
        multiprocessing.Array("i", 2),
        pipe_end,
        pool,
        int | str,
        types.DynamicClassAttribute(lambda self: 1),
        super(_Graph, graph),
        weakref.finalize(graph, lambda: None),
    ]
    try:
        for value in values:
            monkeypatch.setattr(
                bootstrap, "get_graphiti_client",
                lambda v=value: _client_returning(v),
            )
            with pytest.raises(RuntimeError, match="did not become ready"):
                await bootstrap.ensure_graphiti_ready()
    finally:
        pool.terminate()
        pool.join()
        pipe_end.close()
        pipe_peer.close()
        for value in values:
            close = getattr(value, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


@pytest.mark.asyncio
async def test_bootstrap_ordinary_graph_still_passes(monkeypatch):
    graph = NS(driver=object())
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(graph)
    )
    assert await bootstrap.ensure_graphiti_ready() is graph
