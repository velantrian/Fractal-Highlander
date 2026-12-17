"""Bootstrap pending-work / execution-machinery category hardening.

Probes (2026-12-16): ensure_graphiti_ready already rejected a nested
awaitable, locks, threads and queues from the threading/queue modules,
but attested the same categories in their other spellings -- a
concurrent.futures.Future (not awaitable, so the nested-awaitable gate
missed it), an Executor, an asyncio Handle/Queue/StreamReader, a
contextvars Context/ContextVar, threading.local, the Ellipsis /
NotImplemented singleton placeholders, a multiprocessing.Process and a
subprocess.Popen -- handing callers pending work or execution
machinery to run memory operations against instead of a graph.
"""
import asyncio
import concurrent.futures
import contextvars
import multiprocessing
import subprocess
import sys
import threading
from types import SimpleNamespace as NS

import pytest

from core import bootstrap


def _client_returning(value):
    class _Client:
        async def ensure_ready(self):
            return value

    return _Client()


@pytest.mark.asyncio
async def test_bootstrap_pending_work_is_not_ready(monkeypatch):
    loop = asyncio.get_running_loop()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    popen = subprocess.Popen([sys.executable, "-c", "pass"])
    values = [
        concurrent.futures.Future(),
        executor,
        loop.call_soon(lambda: None),
        loop.call_later(60, lambda: None),
        asyncio.Queue(),
        asyncio.PriorityQueue(),
        asyncio.LifoQueue(),
        asyncio.StreamReader(),
        contextvars.copy_context(),
        contextvars.ContextVar("probe"),
        threading.local(),
        Ellipsis,
        NotImplemented,
        multiprocessing.Process(target=lambda: None),
        popen,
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
        executor.shutdown(wait=False)
        popen.wait()
        for value in values:
            if isinstance(value, asyncio.Handle):
                value.cancel()


@pytest.mark.asyncio
async def test_bootstrap_ordinary_graph_still_passes(monkeypatch):
    graph = NS(driver=object())
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(graph)
    )
    assert await bootstrap.ensure_graphiti_ready() is graph
