"""Attestation hardening: bootstrap / late_writes / llm (2026-12-16).

Confirmed holes: a hostile metaclass forged type(obj).__mro__/vars(cls)
and set-hash leaked driver text; wait_for did not hold the deadline
against CancelledError suppression and cleanup got a fresh full budget;
whole non-graph categories attested as ready; late_writes id twins,
EvilList __bool__ skipping reopen, silent 10k truncation; llm keys with
spaces, non-ASCII digit context, missing finish_reason attested,
reasoning_effort='HIGH' and extra message keys silently dropped.
"""
import argparse
import ast
import asyncio
import collections.abc as abc
import contextlib
import ctypes
import datetime
import graphlib
import hashlib
import hmac
import http.client
import inspect
import io
import json
import logging
import pickle
import selectors
import ssl
import string
import struct
import sys
import time
import xmlrpc.client
import zipfile
import zoneinfo
from types import SimpleNamespace as NS

import pytest

from core import bootstrap, late_writes as lw, llm

SECRET = "bolt://user:SECRET@host"


def _client_returning(value):
    class _Client:
        async def ensure_ready(self):
            return value

    return _Client()


def _run_ready(monkeypatch, value):
    monkeypatch.setattr(
        bootstrap, "get_graphiti_client", lambda: _client_returning(value))
    return asyncio.run(bootstrap.ensure_graphiti_ready())


# --- 1. hostile metaclass -------------------------------------------------

class _Meta(type):
    @property
    def __mro__(cls):
        return (object,)

    @property
    def __dict__(cls):
        raise RuntimeError(SECRET)

    def __hash__(cls):
        raise RuntimeError(SECRET)

    def __eq__(cls, other):
        raise RuntimeError(SECRET)


def test_evil_list_forged_mro_refused_no_leak(monkeypatch):
    class EvilList(list, metaclass=_Meta):
        pass

    with pytest.raises(RuntimeError, match="did not become ready") as exc:
        _run_ready(monkeypatch, EvilList())
    assert "SECRET" not in str(exc.value)


def test_honest_graph_with_hostile_metaclass_still_ready(monkeypatch):
    class Graph(metaclass=_Meta):
        pass

    graph = Graph()
    assert _run_ready(monkeypatch, graph) is graph


# --- 2. deadline / cancellation / cleanup budget --------------------------

def test_suppressing_client_times_out_at_bound(monkeypatch):
    stop = []

    class _Client:
        async def ensure_ready(self):
            while not stop:
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    continue
            return object()

    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _Client())

    async def scenario():
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(bootstrap.ensure_graphiti_ready(), 2)
        assert time.monotonic() - started < 0.45
        stop.append(True)
        for task in list(bootstrap._ABANDONED_TASKS):
            task.cancel()
        await asyncio.sleep(0.05)

    asyncio.run(scenario())


def test_outer_cancel_not_swallowed_by_suppressing_client(monkeypatch):
    stop = []

    class _Client:
        async def ensure_ready(self):
            while not stop:
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    continue
            return object()

    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 30.0)
    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _Client())

    async def scenario():
        task = asyncio.create_task(bootstrap.ensure_graphiti_ready())
        await asyncio.sleep(0.05)
        started = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(task), 2)
        assert time.monotonic() - started < 0.4
        stop.append(True)
        for abandoned in list(bootstrap._ABANDONED_TASKS):
            abandoned.cancel()
        await asyncio.sleep(0.05)

    asyncio.run(scenario())


def test_cleanup_gets_remaining_budget_not_fresh(monkeypatch):
    async def scenario():
        async def pending_work():
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                await asyncio.sleep(0.6)

        nested = asyncio.create_task(pending_work())

        class _Client:
            async def ensure_ready(self):
                await asyncio.sleep(0.25)
                return nested

        monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 0.3)
        monkeypatch.setattr(
            bootstrap, "get_graphiti_client", lambda: _Client())
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="did not become ready"):
            await bootstrap.ensure_graphiti_ready()
        assert time.monotonic() - started < 0.45
        await asyncio.sleep(0.7)

    asyncio.run(scenario())


def test_asyncgen_aclose_suppression_bounded_by_remaining(monkeypatch):
    async def scenario():
        async def agen():
            try:
                yield 1
            finally:
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    await asyncio.sleep(0.6)

        gen = agen()
        await gen.__anext__()

        class _Client:
            async def ensure_ready(self):
                await asyncio.sleep(0.25)
                return gen

        monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 0.3)
        monkeypatch.setattr(
            bootstrap, "get_graphiti_client", lambda: _Client())
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="did not become ready"):
            await bootstrap.ensure_graphiti_ready()
        assert time.monotonic() - started < 0.45
        await asyncio.sleep(0.7)

    asyncio.run(scenario())


def test_sync_generator_close_hang_does_not_block_gate(monkeypatch):
    def gen():
        try:
            yield 1
        finally:
            time.sleep(0.6)

    g = gen()
    next(g)
    monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 0.3)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="did not become ready"):
        _run_ready(monkeypatch, g)
    assert time.monotonic() - started < 0.45
    time.sleep(0.4)  # daemon cleanup thread finishes


def test_task_subclass_sync_cancel_hang_bypassed(monkeypatch):
    async def scenario():
        class EvilTask(asyncio.Task):
            def cancel(self, *a, **kw):
                time.sleep(0.6)
                return True

        async def work():
            await asyncio.sleep(10)

        nested = EvilTask(work())
        monkeypatch.setattr(bootstrap, "_READY_TIMEOUT_SECONDS", 0.3)
        monkeypatch.setattr(
            bootstrap, "get_graphiti_client",
            lambda: _client_returning(nested))
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="did not become ready"):
            await bootstrap.ensure_graphiti_ready()
        assert time.monotonic() - started < 0.45
        await asyncio.sleep(0.05)

    asyncio.run(scenario())


# --- 3. non-graph categories ----------------------------------------------

class _Set(abc.Set):
    def __contains__(self, x):
        return False

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0


class _MutableSet(abc.MutableSet):
    def __contains__(self, x):
        return False

    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0

    def add(self, x):
        pass

    def discard(self, x):
        pass


class _AsyncIterator(abc.AsyncIterator):
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration


class _AsyncIterable(abc.AsyncIterable):
    def __aiter__(self):
        return _AsyncIterator()


class _DuckCall:
    def __call__(self):
        pass


class _DuckGet:
    def __get__(self, obj, objtype=None):
        return self


class _DuckBuffer:
    def __buffer__(self, flags):
        return memoryview(b"x")


class _DuckAiter:
    def __aiter__(self):
        return _AsyncIterator()


def _category_instances():
    selector = selectors.DefaultSelector()
    # asyncio.Runner exists since Python 3.11.
    runners = [asyncio.Runner()] if sys.version_info >= (3, 11) else []
    instances = [
        _Set(), _MutableSet(), _AsyncIterator(), _AsyncIterable(),
        _DuckCall(), _DuckGet(), _DuckBuffer(), _DuckAiter(),
        datetime.timezone.utc, zoneinfo.ZoneInfo("UTC"),
        hmac.new(b"k", b"m", hashlib.sha256),
        ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT), ssl.MemoryBIO(),
        selector, ctypes.CDLL(None), logging.getLogger("probe"),
        *runners, struct.Struct("i"), json.JSONEncoder(),
        pickle.Pickler(io.BytesIO()), contextlib.ExitStack(),
        graphlib.TopologicalSorter(), string.Template("x"),
        inspect.signature(len), ast.parse("x = 1"),
        zipfile.ZipInfo("a"), http.client.HTTPConnection("example.com"),
        xmlrpc.client.ServerProxy("http://example.com"),
        argparse.Namespace(), ctypes.c_int(3),
    ]
    return instances, (selector, *runners)


def test_non_graph_categories_refused(monkeypatch):
    instances, closables = _category_instances()
    try:
        for value in instances:
            with pytest.raises(RuntimeError, match="did not become ready"):
                _run_ready(monkeypatch, value)
    finally:
        for closable in closables:
            closable.close()


def test_plain_object_and_namespace_still_pass(monkeypatch):
    graph = object()
    assert _run_ready(monkeypatch, graph) is graph
    ns = NS(driver=object())
    assert _run_ready(monkeypatch, ns) is ns


# --- 4. late_writes --------------------------------------------------------

@pytest.mark.parametrize("bad", [
    "personal\u2010x", "personal\u00b7x", "personal\u00a6x",
    "personal\u0661", "personal\u02cdx", "personal\u02bcx",
    "personal\u2216x", "personal\u2027x", "personal\u2758x",
])
def test_require_id_separator_dot_pipe_digit_twins_refused(bad):
    with pytest.raises(ValueError):
        lw._require_id(bad, "group_id")


def test_require_id_honest_still_passes():
    assert lw._require_id("personal-x.y:1", "group_id") == "personal-x.y:1"


def test_finish_chat_attempts_evil_list_bool_still_reopens():
    class EvilList(list):
        def __bool__(self):
            return False

    queries = []

    class Driver:
        async def execute_query(self, cypher, **params):
            queries.append(cypher)
            return NS(records=[{"events": []}])

    attempts = EvilList([{"id": "a1", "group": "personal",
                          "uuid": None, "revision": 0}])
    asyncio.run(lw.finish_chat_attempts(
        NS(driver=Driver()), attempts, completed=True))
    assert queries, "reopen sweep was skipped by a lying __bool__"


def test_rows_truncation_is_flagged(monkeypatch):
    monkeypatch.setattr(lw, "_MAX_ROWS", 5)

    class Driver:
        async def execute_query(self, cypher, **params):
            return NS(records=({"id": str(i)} for i in range(50)))

    rows = asyncio.run(lw._rows(NS(driver=Driver()), "MATCH ..."))
    assert len(rows) == 5
    assert rows.truncated is True


def test_contain_and_list_truncation_flagged(monkeypatch):
    monkeypatch.setattr(lw, "_MAX_ROWS", 20)
    monkeypatch.setattr(lw, "_CONTAIN_BATCH", 10)

    class Driver:
        async def execute_query(self, cypher, **params):
            seen = set(params.get("seen") or [])
            base = len(seen)
            if "FractalIngestClaim" in cypher and "RETURN c.claim_key" in cypher:
                return NS(records=[
                    {"k": f"k{base + i}", "g": "personal\u2800",
                     "r": 1, "u": f"u{base + i}"} for i in range(10)])
            if "FractalChatWriteAttempt" in cypher and "RETURN a.attempt_id" in cypher:
                return NS(records=[])
            return NS(records=[])

    out = asyncio.run(lw.contain_known_unsettled_writes(NS(driver=Driver())))
    assert out == {"contained": 0}  # shape unchanged for callers
    assert out.truncated is True

    class ListDriver:
        async def execute_query(self, cypher, **params):
            seen = set(params.get("seen") or [])
            base = len(seen)
            if "FractalIngestClaim" in cypher:
                return NS(records=[
                    {"kind": "ingest", "key": f"k{base + i}",
                     "group_id": "personal", "state": "OPEN",
                     "episode_uuid": None, "attempted_at": None,
                     "events": ["ev1"]} for i in range(10)])
            return NS(records=[])

    listed = asyncio.run(lw.list_unsettled_writes(NS(driver=ListDriver())))
    assert len(listed) == 20
    assert listed.truncated is True


# --- 5. llm ----------------------------------------------------------------

@pytest.mark.parametrize("key", ["sk-abc123 ", " sk-abc123",
                                 "sk-abc\u00a0123", "sk-abc 123",
                                 "sk-abc123\u2003"])
def test_api_key_with_space_refused(monkeypatch, key):
    monkeypatch.setattr(llm, "_aclient", None)
    monkeypatch.setenv("OPENAI_API_KEY", key)
    assert llm.get_async_client() is None


def test_context_non_ascii_digit_refused():
    with pytest.raises(ValueError):
        llm._clean_context("chat\u0661")
    assert llm._clean_context("chat1") == "chat1"


def _llm_client(content="ok", finish="stop", omit_finish=False):
    class Completions:
        async def create(self, **kw):
            choice = NS(message=NS(content=content))
            if not omit_finish:
                choice.finish_reason = finish
            return NS(choices=[choice])

    return NS(chat=NS(completions=Completions()))


@pytest.mark.parametrize("finish,omit", [(None, False), (None, True),
                                         ("length", False),
                                         ("content_filter", False)])
def test_missing_or_incomplete_finish_reason_refused(finish, omit):
    with pytest.raises(RuntimeError, match="incomplete"):
        asyncio.run(llm.llm_chat_response(
            [{"role": "user", "content": "hi"}],
            client=_llm_client(finish=finish, omit_finish=omit)))


def test_reasoning_effort_uppercase_is_error_not_silent_drop():
    with pytest.raises(ValueError):
        asyncio.run(llm.llm_chat_response(
            [{"role": "user", "content": "hi"}],
            client=_llm_client(), reasoning_effort="HIGH"))


def test_extra_message_keys_are_error_not_silent_drop():
    with pytest.raises((TypeError, ValueError)):
        asyncio.run(llm.llm_chat_response(
            [{"role": "user", "content": "hi", "name": "x"}],
            client=_llm_client()))
