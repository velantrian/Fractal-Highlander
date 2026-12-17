"""core/embeddings hostile-logger must never mask cache/client outcomes.

Probed 2026-12-17 (HOLES=8/8 raw sites): raw logger calls let a
hostile/broken logger raising BaseException escape verbatim with its
message -- losing an already-saved cache result, breaking save()/load
"never raises" containment, and crashing get_async_client() instead of
returning None. All 10 sites now go through _safe_log, mirroring
core.memory_ops/api.jobs/knowledge.ingest. Sync call, no await point:
no genuine cancellation is swallowed.
"""
import ast
import asyncio
from pathlib import Path

import pytest

from core import embeddings as emb

SECRET = "SECRET-XYZ"


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError,
        asyncio.CancelledError]


class Hostile:
    def __init__(self, exc):
        self.exc = exc
        self.calls = []

    def __getattr__(self, name):
        def fn(*a, **k):
            self.calls.append(name)
            raise self.exc(SECRET)
        return fn


@pytest.fixture(params=EXCS)
def hostile(request, monkeypatch):
    h = Hostile(request.param)
    monkeypatch.setattr(emb, "logger", h)
    return h


def test_load_too_large(hostile, tmp_path, monkeypatch):
    f = tmp_path / "big.json"
    f.write_text("x" * 100)
    monkeypatch.setattr(emb, "MAX_CACHE_FILE_BYTES", 10)
    c = emb.EmbeddingCache(max_size=10, cache_file=f)
    retained, expired = c._load_from_disk()
    assert (len(retained), expired) == (0, 0)
    assert hostile.calls == ["warning"]


def test_ensure_loaded_failure(hostile, tmp_path):
    c = emb.EmbeddingCache(max_size=10, cache_file=tmp_path / "n.json")
    c._load_from_disk = lambda: (_ for _ in ()).throw(RuntimeError("x"))
    asyncio.run(c._ensure_loaded())
    assert c._loaded is True
    assert hostile.calls == ["warning"]


def test_ensure_loaded_info(hostile, tmp_path):
    f = tmp_path / "ok.json"
    f.write_text('{"k|m": [0.1, 0.2]}')
    c = emb.EmbeddingCache(max_size=10, cache_file=f)
    asyncio.run(c._ensure_loaded())
    assert len(c._cache) == 1
    assert hostile.calls == ["info"]


def test_save_failure(hostile, tmp_path):
    c = emb.EmbeddingCache(max_size=10,
                           cache_file=tmp_path / "nope" / "c.json")
    c._loaded = True
    c._dirty = True
    c._cache["k|m"] = emb.CacheEntry(embedding=[0.1])
    asyncio.run(c.save())  # never raises for write failures
    assert hostile.calls == ["warning"]


def test_save_debug(hostile, tmp_path):
    c = emb.EmbeddingCache(max_size=10, cache_file=tmp_path / "s.json")
    c._loaded = True
    c._dirty = True
    c._cache["k|m"] = emb.CacheEntry(embedding=[0.1])
    asyncio.run(c.save())
    assert (tmp_path / "s.json").exists()
    assert hostile.calls == ["debug"]


def test_save_after_removal_self_cancel(hostile, tmp_path):
    c = emb.EmbeddingCache(max_size=10, cache_file=tmp_path / "r.json")

    async def self_cancel():
        raise asyncio.CancelledError()

    c.save = self_cancel
    asyncio.run(c._save_after_removal())
    assert hostile.calls == ["warning"]


def test_no_api_key(hostile, monkeypatch):
    for k in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID",
              "OPENAI_PROJECT_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(emb, "_aclient", None)
    monkeypatch.setattr(emb, "_aclient_identity", None)
    assert emb.get_async_client() is None
    assert hostile.calls == ["warning"]


def test_identity_changed(hostile, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test123456")
    for k in ("OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(emb, "_aclient", object())
    monkeypatch.setattr(emb, "_aclient_identity", ("old",))
    monkeypatch.setattr(emb, "AsyncOpenAI", lambda **kw: object())
    assert emb.get_async_client() is not None
    assert hostile.calls == ["warning"]


def test_honest_logger_still_called(monkeypatch):
    calls = []

    class Honest:
        def __getattr__(self, name):
            return lambda *a, **k: calls.append((name, a))

    monkeypatch.setattr(emb, "logger", Honest())
    emb._safe_log("info", "hello %s", "world")
    assert calls == [("info", ("hello %s", "world"))]


def test_no_raw_logger_sites():
    src = Path(emb.__file__).read_text()
    tree = ast.parse(src)
    raw = [n for n in ast.walk(tree)
           if isinstance(n, ast.Attribute)
           and isinstance(n.value, ast.Name) and n.value.id == "logger"
           and n.attr in ("debug", "info", "warning", "error",
                          "exception", "critical")]
    # Only the single guarded call inside _safe_log may remain.
    assert len(raw) == 0
