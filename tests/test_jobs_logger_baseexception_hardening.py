"""api/jobs hostile-logger must never mask job-state outcomes.

Probed 2026-12-17 (HOLES=7/8): raw logger calls in api/jobs.py let a
hostile/broken logger raising BaseException escape verbatim with its
message after the job was already created/updated/deleted/cleaned
up/evicted, so the caller lost the id/verdict of a state change that
had in fact happened. All 8 sites now go through _safe_log, mirroring
core.memory_ops/core.llm. Sync call, no await point: no genuine
cancellation is swallowed.
"""
import ast
import asyncio
from pathlib import Path

import pytest

from api import jobs


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError,
        asyncio.CancelledError]
SECRET = "SECRET-XYZ"


class Hostile:
    def __init__(self, exc):
        self.exc = exc

    def __getattr__(self, name):
        def raiser(*a, **k):
            raise self.exc(SECRET)
        return raiser


@pytest.fixture(autouse=True)
def _clean():
    jobs._upload_jobs.clear()
    yield
    jobs._upload_jobs.clear()


@pytest.mark.parametrize("exc", EXCS)
def test_create_survives_hostile_logger(monkeypatch, exc):
    monkeypatch.setattr(jobs, "logger", Hostile(exc))
    jid = jobs.create_upload_job()
    assert type(jid) is str and jid
    assert jid in jobs._upload_jobs


@pytest.mark.parametrize("exc", EXCS)
def test_update_outcomes_survive_hostile_logger(monkeypatch, exc):
    jid = jobs.create_upload_job()
    monkeypatch.setattr(jobs, "logger", Hostile(exc))
    assert jobs.update_upload_job("no-such-job-id") is False
    assert jobs.update_upload_job(jid, bogus_field=1) is False
    assert jobs.update_upload_job(jid, processed_chunks=1) is True


@pytest.mark.parametrize("exc", EXCS)
def test_delete_and_cleanup_survive_hostile_logger(monkeypatch, exc):
    jid = jobs.create_upload_job()
    old = jobs.create_upload_job()
    jobs._upload_jobs[old]["started_at"] = "2020-01-01T00:00:00+00:00"
    monkeypatch.setattr(jobs, "logger", Hostile(exc))
    assert jobs.delete_upload_job(jid) is True
    assert jobs.cleanup_old_jobs(24) == 1


@pytest.mark.parametrize("exc", EXCS)
def test_evict_foreign_terminal_survives_hostile_logger(monkeypatch, exc):
    monkeypatch.setattr(jobs, "MAX_JOBS", 1)
    jid = jobs.create_upload_job(owner_id="owner-a")
    jobs._upload_jobs[jid]["stage"] = "done"
    monkeypatch.setattr(jobs, "logger", Hostile(exc))
    new_id = jobs.create_upload_job(owner_id="owner-b")
    assert type(new_id) is str and new_id
    assert jid not in jobs._upload_jobs


def test_honest_logger_still_called(monkeypatch):
    calls = []

    class Honest:
        def __getattr__(self, name):
            return lambda *a, **k: calls.append(name)

    monkeypatch.setattr(jobs, "logger", Honest())
    jid = jobs.create_upload_job()
    assert jobs.update_upload_job(jid, processed_chunks=1) is True
    assert jobs.delete_upload_job(jid) is True
    assert calls == ["debug", "debug", "debug"]


def test_no_raw_logger_calls():
    src = Path(jobs.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    raw = [n for n in ast.walk(tree)
           if isinstance(n, ast.Call)
           and isinstance(n.func, ast.Attribute)
           and isinstance(n.func.value, ast.Name)
           and n.func.value.id == "logger"]
    assert raw == []
