"""app.py hostile-logger containment (last raw logger.* residue).

Probed 2026-12-17 (HOLES=40/40 x2, 8 paths x KeyboardInterrupt/
SystemExit/custom BaseException/RuntimeError/CancelledError): the 11
raw logger calls in app.py let a hostile or broken logger escape
verbatim with its message -- replacing the honest 503 health body,
504/502 transcription errors, adaptive plain-reply fallback,
upload-spawn 503 and recorded upload-job error, and crashing the
lifespan drain and a completed chat reply; a logger-raised
CancelledError also impersonated genuine outer cancellation. All 11
sites now go through _safe_log, mirroring core.safe_graphiti/queries.
Sync call, no await point: no genuine cancellation is swallowed.
"""
import ast
import asyncio
import os
import pathlib

os.environ.setdefault("FRACTAL_API_TOKEN", "test-token-123")
os.environ.setdefault("FRACTAL_USER_ID", "velan")

import pytest
from fastapi import HTTPException

import app as m

ROOT = pathlib.Path(__file__).resolve().parent.parent


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError,
        asyncio.CancelledError]


class Hostile:
    def __init__(self, exc):
        self.exc = exc

    def __getattr__(self, name):
        def raiser(*a, **k):
            raise self.exc("SECRET")
        return raiser


class FakeFile:
    filename = "voice.webm"

    def __init__(self, raw=b"hello text"):
        self.raw = raw

    async def read(self, n=-1):
        return self.raw


def _hostile(monkeypatch, exc):
    monkeypatch.setattr(m, "logger", Hostile(exc))


@pytest.mark.parametrize("exc", EXCS)
def test_health_503_not_masked(exc, monkeypatch):
    _hostile(monkeypatch, exc)
    async def dep():
        raise RuntimeError("driver down")
    monkeypatch.setattr(m, "get_graphiti_dep", dep)
    r = asyncio.run(m.health_check())
    assert r.status_code == 503


@pytest.mark.parametrize("exc", EXCS)
def test_adaptive_decision_fallback_not_masked(exc, monkeypatch):
    _hostile(monkeypatch, exc)
    def boom(msg):
        raise RuntimeError("classify down")
    monkeypatch.setattr(m, "classify", boom)
    assert m._adaptive_decision("hello") is None


@pytest.mark.parametrize("exc", EXCS)
def test_adaptive_envelope_submit_fallback_not_masked(exc, monkeypatch):
    _hostile(monkeypatch, exc)
    class Ledger:
        def submit(self, reply, decision):
            raise RuntimeError("ledger down")
    monkeypatch.setattr(m, "_answer_ledger", Ledger())
    assert m._adaptive_envelope("q", "a", decision=object()) is None


@pytest.mark.parametrize("exc", EXCS)
def test_envelope_no_loop_warning_not_masked(exc, monkeypatch):
    _hostile(monkeypatch, exc)
    # Sync caller, provisional envelope: the no-event-loop warning
    # site must not eat the envelope.
    env = m._adaptive_envelope("сколько раз я говорил?", "три")
    assert env is not None
    assert env.status.value == "provisional"


@pytest.mark.parametrize("exc", EXCS)
def test_envelope_spawn_failure_not_masked(exc, monkeypatch):
    _hostile(monkeypatch, exc)
    def boom_spawn(coro, name=None):
        raise RuntimeError("registry full")
    monkeypatch.setattr(m, "spawn", boom_spawn)

    async def run():
        return m._adaptive_envelope("сколько раз я говорил?", "три")
    env = asyncio.run(run())
    assert env is not None
    assert env.status.value == "provisional"


@pytest.mark.parametrize("exc", EXCS)
def test_lifespan_drain_info_not_masked(exc, monkeypatch):
    _hostile(monkeypatch, exc)
    monkeypatch.setattr(m, "cleanup_old_jobs", lambda: None)

    async def fake_drain(timeout=None):
        return (1, 0)
    monkeypatch.setattr(m, "drain", fake_drain)

    async def run():
        async with m.lifespan(m.app):
            pass
        return True
    assert asyncio.run(run())


def _transcribe(monkeypatch, kind):
    import core.llm as llm

    class Create:
        def create(self, **kw):
            async def coro():
                return object()
            return coro()

    class Client:
        class audio:
            transcriptions = Create()
    monkeypatch.setattr(llm, "get_async_client", lambda: Client())

    async def fake_bounded(awaitable, timeout):
        awaitable.close()
        if kind == "timeout":
            raise TimeoutError()
        raise RuntimeError("provider down")
    monkeypatch.setattr(m, "bounded_await", fake_bounded)
    with pytest.raises(HTTPException) as ei:
        asyncio.run(m.transcribe_audio(file=FakeFile()))
    return ei.value.status_code


@pytest.mark.parametrize("exc", EXCS)
def test_transcribe_timeout_504_not_masked(exc, monkeypatch):
    _hostile(monkeypatch, exc)
    assert _transcribe(monkeypatch, "timeout") == 504


@pytest.mark.parametrize("exc", EXCS)
def test_transcribe_failure_502_not_masked(exc, monkeypatch):
    _hostile(monkeypatch, exc)
    assert _transcribe(monkeypatch, "fail") == 502


@pytest.mark.parametrize("exc", EXCS)
def test_ingest_job_error_recorded_not_masked(exc, monkeypatch):
    _hostile(monkeypatch, exc)
    def boom_client():
        raise RuntimeError("no client")
    monkeypatch.setattr(m, "get_graphiti_client", boom_client)
    seen = {}
    monkeypatch.setattr(m, "update_upload_job",
                        lambda job_id, **kw: seen.update(kw))
    asyncio.run(m.run_ingest_job("j1", "text", None, "knowledge", "velan", 0))
    assert seen.get("stage") == "error"


@pytest.mark.parametrize("exc", EXCS)
def test_upload_spawn_503_not_masked(exc, monkeypatch):
    _hostile(monkeypatch, exc)
    async def dep():
        return object()
    monkeypatch.setattr(m, "get_graphiti_dep", dep)

    async def fake_state(graphiti):
        return (0, None)
    monkeypatch.setattr(m, "read_erasure_state", fake_state)
    monkeypatch.setattr(m, "cleanup_old_jobs", lambda: None)
    monkeypatch.setattr(m, "create_upload_job", lambda owner_id=None: "job1")
    monkeypatch.setattr(m, "set_job_timing", lambda *a, **k: None)
    monkeypatch.setattr(m, "update_upload_job", lambda *a, **k: None)

    def boom_spawn(coro, name=None):
        raise RuntimeError("registry full")
    monkeypatch.setattr(m, "spawn", boom_spawn)
    with pytest.raises(HTTPException) as ei:
        asyncio.run(m.upload_file(
            file=FakeFile(), source_description="uploaded_file",
            memory_type="knowledge", user_id=None))
    assert ei.value.status_code == 503


@pytest.mark.parametrize("exc", EXCS)
def test_chat_completed_info_not_masked(exc, monkeypatch):
    _hostile(monkeypatch, exc)
    import core.llm as llm
    import core.memory_ops as memory_ops
    import simple_chat_agent as sca

    async def dep():
        return object()
    monkeypatch.setattr(m, "get_graphiti_dep", dep)
    monkeypatch.setattr(llm, "get_async_client", lambda: object())
    monkeypatch.setattr(memory_ops, "MemoryOps", lambda g, u: object())

    class Agent:
        last_persist_id = None

        def __init__(self, client, ops):
            pass

        async def answer_core(self, message, route=None):
            return ("ответ", None, None)
    monkeypatch.setattr(sca, "SimpleChatAgent", Agent)
    resp = asyncio.run(m.chat(m.ChatRequest(message="привет")))
    assert resp.reply == "ответ"


def test_healthy_logger_still_receives(monkeypatch):
    calls = []

    class Recording:
        def __getattr__(self, name):
            return lambda *a, **k: calls.append((name, a, k))
    monkeypatch.setattr(m, "logger", Recording())
    m._safe_log("error", "Upload job %s failed: %s", "j1", "RuntimeError")
    assert calls == [("error", ("Upload job %s failed: %s", "j1",
                                 "RuntimeError"), {})]


def test_no_raw_logger_sites_in_app():
    tree = ast.parse((ROOT / "app.py").read_text())
    raw = [node.lineno for node in ast.walk(tree)
           if isinstance(node, ast.Call)
           and isinstance(node.func, ast.Attribute)
           and isinstance(node.func.value, ast.Name)
           and node.func.value.id == "logger"]
    assert raw == []
