"""Jobs cap/lock, Lucene escape, import bounded read (2026-12-15 pass)."""
import asyncio
import threading

import pytest

from api import jobs
from core import memory_import
from knowledge import retrieval


@pytest.fixture(autouse=True)
def _clean_jobs():
    with jobs._lock:
        jobs._upload_jobs.clear()
    yield
    with jobs._lock:
        jobs._upload_jobs.clear()


def test_jobs_registry_is_capped_terminal_first(monkeypatch):
    monkeypatch.setattr(jobs, "MAX_JOBS", 3)
    a = jobs.create_upload_job()
    b = jobs.create_upload_job()
    c = jobs.create_upload_job()
    jobs.finish_upload_job(b, {"completeness": "failed", "chunks": 0})
    d = jobs.create_upload_job()  # evicts terminal b, keeps active a/c
    assert jobs.get_job_count() == 3
    assert jobs.get_upload_job(b) is None
    assert all(jobs.get_upload_job(x) for x in (a, c, d))
    e = jobs.create_upload_job()  # no terminal: evicts oldest a
    assert jobs.get_upload_job(a) is None and jobs.get_upload_job(e)


def test_jobs_concurrent_create_update_cleanup_no_crash(monkeypatch):
    monkeypatch.setattr(jobs, "MAX_JOBS", 50)
    errors = []

    def worker():
        try:
            for _ in range(40):
                jid = jobs.create_upload_job()
                jobs.update_upload_job(jid, stage="ingest", processed_chunks=1)
                jobs.get_upload_job(jid)
                jobs.get_all_jobs()
                jobs.cleanup_old_jobs(24)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not errors
    assert jobs.get_job_count() <= 50


def _captured_query(query, **kw):
    captured = {}

    class Driver:
        async def execute_query(self, cypher, **params):
            captured.update(params)
            return type("R", (), {"records": []})()

    class G:
        driver = Driver()

    asyncio.run(retrieval.search_knowledge(G(), query, **kw))
    return captured.get("q")


def test_lucene_syntax_is_data_not_query():
    q = _captured_query("*:* OR name:secret AND +Велан -x NOT y")
    assert q == r"\*\:\* or name\:secret and \+Велан \-x not y"
    assert _captured_query("обычный запрос") == "обычный запрос"


def test_mixed_script_group_id_rejected():
    # Cyrillic а inside a Latin namespace is a look-alike partition.
    with pytest.raises(ValueError):
        _captured_query("hello", group_id="personаl")
    assert _captured_query("hello", group_id="personal") == "hello"


def test_import_read_is_bounded_not_stat_then_read(tmp_path, monkeypatch):
    monkeypatch.setattr(memory_import, "MAX_IMPORT_BYTES", 8)
    big = tmp_path / "big.json"
    big.write_text('{"x": "0123456789"}', encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds"):
        memory_import._read_bounded(big)
    ok = tmp_path / "ok.txt"
    ok.write_text("12345678", encoding="utf-8")
    assert memory_import._read_bounded(ok) == "12345678"
