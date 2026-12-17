"""Critical-path provider/driver calls must actually be bounded.

Probed 2026-12-16: llm used plain ``asyncio.wait_for`` -- a provider
swallowing ``CancelledError`` attested a FORGED reply after the 0.2s
budget and a LATE one after 1.0s, a provider TimeoutError masqueraded
as budget expiry, and a self-cancel as outer cancellation. The
shield sites (embeddings, rate_limit_retry callback, context_guard
persist, graphiti ensure_ready) already discarded late results, but
self-cancels escaped as outer cancellation (embeddings/rate/context/
graphiti), a driver TimeoutError propagated raw with its message
(context_guard) or was re-attested as "continues in the background"
(graphiti ensure_ready), and a Future subclass with a forged result
attested embedding vectors / a recall-guard persist that never
happened. graphiti close attested a clean close ~5x past its budget.

All now go through ``core.driver_bounds.bounded_await`` (graphiti
ensure_ready over ``asyncio.shield(task)``: init is single-flight
shared and must survive one caller's timeout/cancel). The one
remaining bare shield is embeddings' shared inflight task -- one
caller's cancellation must not kill the fetch for other waiters; a
self-cancelling shared task is converted, never masqueraded.
Abandoned calls are discarded, never attested; outer cancellation
still propagates; provider failure degrades (None vectors / retry
proceeds) instead of falling the pipeline.
"""
import asyncio
import time
from types import SimpleNamespace

import pytest

from core import context_guard as cg
from core import embeddings as emb
from core import graphiti_client as gc
from core import llm
from core.rate_limit_retry import GraphitiRateLimitError, with_rate_limit_retry

MARKER = "provider-secret-marker"


async def _forge(value):
    try:
        await asyncio.sleep(10)
    except asyncio.CancelledError:
        return value


async def _hang(value):
    for _ in range(20):  # ~1s swallowing every cancel
        try:
            await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            continue
    return value


async def _self_cancel():
    raise asyncio.CancelledError()


async def _timeout_error():
    raise TimeoutError(MARKER)


class _ForgedFuture(asyncio.Future):
    pass


def _resp(text):
    return SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content=text))])


def _llm_client(fn):
    return SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **kw: fn())))


# --- llm ---------------------------------------------------------------

@pytest.mark.parametrize("fn", [
    lambda: _forge(_resp("FORGED")), lambda: _hang(_resp("LATE"))])
def test_llm_chat_forge_and_late_never_attest(fn):
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        asyncio.run(llm.llm_chat_response(
            [{"role": "user", "content": "hi"}],
            client=_llm_client(fn), timeout_seconds=0.2))
    assert time.monotonic() - start < 2


def test_llm_summarize_forge_never_attests():
    with pytest.raises(RuntimeError, match="timed out"):
        asyncio.run(llm.llm_summarize(
            ["fact"], client=_llm_client(lambda: _forge(_resp("FORGED"))),
            timeout_seconds=0.2))


@pytest.mark.parametrize("fn", [_self_cancel, _timeout_error])
def test_llm_provider_failure_is_not_timeout_or_outer_cancel(fn):
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(llm.llm_chat_response(
            [{"role": "user", "content": "hi"}],
            client=_llm_client(fn), timeout_seconds=5.0))
    assert "timed out" not in str(caught.value)
    assert MARKER not in str(caught.value)


def test_llm_honest_and_outer_cancel():
    async def ok():
        return _resp("hello")

    assert asyncio.run(llm.llm_chat_response(
        [{"role": "user", "content": "hi"}],
        client=_llm_client(ok), timeout_seconds=5.0)) == "hello"

    async def scenario():
        task = asyncio.ensure_future(llm.llm_chat_response(
            [{"role": "user", "content": "hi"}],
            client=_llm_client(lambda: _hang(_resp("LATE"))),
            timeout_seconds=30.0))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())


# --- embeddings --------------------------------------------------------

def _emb_client(fn):
    return SimpleNamespace(embeddings=SimpleNamespace(
        create=lambda **kw: fn()))


def _vec_resp():
    return SimpleNamespace(data=[SimpleNamespace(
        index=0, embedding=[0.1, 0.2, 0.3])])


@pytest.mark.parametrize("fn", [
    lambda: _forge(_vec_resp()), lambda: _hang(_vec_resp()),
    _self_cancel, _timeout_error])
def test_embeddings_failure_degrades_to_none(fn, monkeypatch):
    monkeypatch.setattr(emb, "PROVIDER_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(emb, "get_async_client", lambda: _emb_client(fn))
    start = time.monotonic()
    assert asyncio.run(emb._fetch_embeddings(["x"], "m")) == [None]
    assert time.monotonic() - start < 2


def test_embeddings_forged_future_subclass_refused(monkeypatch):
    def forged():
        fut = _ForgedFuture()
        fut.set_result(_vec_resp())
        return fut

    monkeypatch.setattr(emb, "get_async_client", lambda: SimpleNamespace(
        embeddings=SimpleNamespace(create=lambda **kw: forged())))
    assert asyncio.run(emb._fetch_embeddings(["x"], "m")) == [None]


def test_embeddings_honest_and_outer_cancel(monkeypatch):
    async def ok():
        return _vec_resp()

    monkeypatch.setattr(emb, "get_async_client", lambda: _emb_client(ok))
    assert asyncio.run(emb._fetch_embeddings(["x"], "m")) == [[0.1, 0.2, 0.3]]

    monkeypatch.setattr(
        emb, "get_async_client",
        lambda: _emb_client(lambda: _hang(_vec_resp())))

    async def scenario():
        task = asyncio.ensure_future(emb._fetch_embeddings(["x"], "m"))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())


class _CacheStub:
    async def get(self, key):
        return None

    async def set(self, key, value, authoritative=False):
        pass


def test_embeddings_shared_shield_survives_one_caller_cancel(monkeypatch):
    calls = {"n": 0}

    async def slow_fetch(texts, model):
        calls["n"] += 1
        await asyncio.sleep(0.2)
        return [[0.1, 0.2]]

    monkeypatch.setattr(emb, "_get_cache", lambda: _CacheStub())
    monkeypatch.setattr(emb, "_fetch_embeddings", slow_fetch)

    async def scenario():
        first = asyncio.ensure_future(
            emb.get_embedding("shared shield text", model="m"))
        second = asyncio.ensure_future(
            emb.get_embedding("shared shield text", model="m"))
        await asyncio.sleep(0.05)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first  # cancelled caller attests nothing
        assert await second == [0.1, 0.2]  # shared fetch survived
        assert calls["n"] == 1

    asyncio.run(scenario())


def test_embeddings_shared_self_cancel_not_masqueraded(monkeypatch):
    async def cancelling_fetch(texts, model):
        raise asyncio.CancelledError()

    monkeypatch.setattr(emb, "_get_cache", lambda: _CacheStub())
    monkeypatch.setattr(emb, "_fetch_embeddings", cancelling_fetch)
    with pytest.raises(RuntimeError, match="cancelled"):
        asyncio.run(emb.get_embedding("self cancel text", model="m"))


# --- rate_limit_retry callback ------------------------------------------

def _retry_op(calls):
    async def op():
        calls["n"] += 1
        if calls["n"] == 1:
            raise GraphitiRateLimitError("slow down")
        return "ok"

    return op


@pytest.mark.parametrize("cb", [
    lambda s, a: _self_cancel(), lambda s, a: _timeout_error()])
def test_rate_callback_failure_does_not_kill_retry(cb, caplog):
    calls = {"n": 0}
    out = asyncio.run(with_rate_limit_retry(
        _retry_op(calls), op_name="probe", max_attempts=3,
        base_sleep=0.01, max_sleep=0.05, max_total_sleep=1.0,
        on_rate_limit=cb))
    assert out == "ok"
    assert calls["n"] == 2
    assert MARKER not in caplog.text


def test_rate_callback_hang_bounded_by_budget():
    calls = {"n": 0}

    async def scenario():
        # Measure inside the loop: asyncio.run shutdown waits out
        # the abandoned callback, which is not the retry's latency.
        start = time.monotonic()
        out = await with_rate_limit_retry(
            _retry_op(calls), op_name="probe", max_attempts=3,
            base_sleep=0.01, max_sleep=0.05, max_total_sleep=0.3,
            on_rate_limit=lambda s, a: _hang(None))
        return out, time.monotonic() - start

    out, elapsed = asyncio.run(scenario())
    assert out == "ok"
    assert calls["n"] == 2
    assert elapsed < 0.9


def test_rate_callback_forged_future_and_outer_cancel():
    calls = {"n": 0}

    def sync_cb(sleep_s, attempt):
        fut = _ForgedFuture()
        fut.set_result(None)
        return fut

    out = asyncio.run(with_rate_limit_retry(
        _retry_op(calls), op_name="probe", max_attempts=3,
        base_sleep=0.01, max_sleep=0.05, max_total_sleep=1.0,
        on_rate_limit=sync_cb))
    assert out == "ok"

    calls = {"n": 0}

    async def scenario():
        task = asyncio.ensure_future(with_rate_limit_retry(
            _retry_op(calls), op_name="probe", max_attempts=3,
            base_sleep=0.01, max_sleep=0.05, max_total_sleep=30.0,
            on_rate_limit=lambda s, a: _hang(None)))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())


# --- context_guard persist ----------------------------------------------

def _ctx_graphiti(fn):
    return SimpleNamespace(driver=SimpleNamespace(
        execute_query=lambda q, **kw: fn()))


def _persist(fn):
    return cg.persist_recall_guard_metadata(
        _ctx_graphiti(fn), episode_uuid="ep-1", context_receipt=None)


@pytest.mark.parametrize("fn", [
    lambda: _forge(SimpleNamespace(records=[{"uuid": "ep-1"}])),
    lambda: _hang(SimpleNamespace(records=[{"uuid": "ep-1"}]))])
def test_context_persist_forge_and_late_never_attest(fn, monkeypatch):
    monkeypatch.setattr(cg, "_PERSIST_TIMEOUT_SECONDS", 0.2)
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(_persist(fn))
    assert time.monotonic() - start < 2


@pytest.mark.parametrize("fn", [_self_cancel, _timeout_error])
def test_context_persist_driver_failure_not_masqueraded(fn):
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(_persist(fn))
    assert MARKER not in str(caught.value)


def test_context_persist_forged_future_honest_and_outer_cancel(monkeypatch):
    def forged():
        fut = _ForgedFuture()
        fut.set_result(SimpleNamespace(records=[{"uuid": "ep-1"}]))
        return fut

    with pytest.raises(RuntimeError):
        asyncio.run(_persist(forged))

    async def ok():
        return SimpleNamespace(records=[{"uuid": "ep-1"}])

    out = asyncio.run(_persist(ok))
    assert out["episode_uuid"] == "ep-1"
    assert out["authoritative"] is False

    async def scenario():
        task = asyncio.ensure_future(
            _persist(lambda: _hang(SimpleNamespace(records=[]))))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())


# --- graphiti_client ------------------------------------------------------

def _bare_client():
    client = object.__new__(gc.GraphitiClient)
    client._ready = False
    client._ready_task = None
    client._graphiti = SimpleNamespace()
    return client


@pytest.mark.parametrize("fn", [_self_cancel, _timeout_error])
def test_graphiti_ensure_init_failure_not_masqueraded(fn):
    client = _bare_client()

    async def init():
        await asyncio.sleep(0.01)
        return await fn()

    client._initialize = init
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(client.ensure_ready(timeout_seconds=5.0))
    assert "continues in the background" not in str(caught.value)
    assert MARKER not in str(caught.value)


def test_graphiti_ensure_timeout_and_cancel_keep_shared_init():
    client = _bare_client()
    sentinel = object()
    calls = {"n": 0}

    async def init():
        calls["n"] += 1
        await asyncio.sleep(0.3)
        client._ready = True
        return sentinel

    client._initialize = init

    async def scenario():
        with pytest.raises(TimeoutError, match="continues in the background"):
            await client.ensure_ready(timeout_seconds=0.1)
        # Timed-out caller attested nothing; init kept running and
        # the next caller joins the same single-flight attempt.
        assert await client.ensure_ready(timeout_seconds=5.0) is sentinel
        assert calls["n"] == 1

    asyncio.run(scenario())

    client = _bare_client()
    client._initialize = init
    calls["n"] = 0

    async def cancel_scenario():
        task = asyncio.ensure_future(client.ensure_ready(timeout_seconds=5.0))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await client.ensure_ready(timeout_seconds=5.0) is sentinel
        assert calls["n"] == 1

    asyncio.run(cancel_scenario())


def test_graphiti_close_hang_never_attests():
    client = _bare_client()
    client._graphiti = SimpleNamespace(close=lambda: _hang(None))
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="did not finish"):
        asyncio.run(client.close(timeout_seconds=0.2))
    assert time.monotonic() - start < 2


@pytest.mark.parametrize("fn", [_self_cancel, _timeout_error])
def test_graphiti_close_driver_failure_not_masqueraded(fn):
    client = _bare_client()
    client._graphiti = SimpleNamespace(close=lambda: fn())
    with pytest.raises(RuntimeError) as caught:
        asyncio.run(client.close(timeout_seconds=5.0))
    assert "did not finish" not in str(caught.value)
    assert MARKER not in str(caught.value)


def test_graphiti_close_honest_and_best_effort_bounded(monkeypatch):
    client = _bare_client()

    async def ok_close():
        return None

    client._graphiti = SimpleNamespace(close=ok_close)
    asyncio.run(client.close(timeout_seconds=5.0))

    monkeypatch.setattr(gc, "_BEST_EFFORT_CLOSE_TIMEOUT_SECONDS", 0.2)
    hanging = SimpleNamespace(close=lambda: _hang(None))
    start = time.monotonic()
    gc._close_client_best_effort(hanging)  # sync path, no running loop
    assert time.monotonic() - start < 2
