"""Memory doctor must not attest forged health (2026-12-15 cycle).

Probed defects: a 10**30 episode total was reported "ok", _safe_text
scanned a 20M-char mutated string to keep 200 chars, empty/garbage
model names attested model_policy "ok" (overall "ok"), and a raising
config.llm property crashed the doctor leaking the exception message.
"""
import asyncio
import time

from core import memory_doctor


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    async def execute_query(self, cypher, **params):
        return _Res([{"ok": 1}])


class _Graphiti:
    driver = _Driver()


def _by_name(status):
    return {c["name"]: c for c in status["checks"]}


def test_huge_totals_are_a_failed_probe_not_health(monkeypatch):
    class _Memory:
        def __init__(self, *args):
            pass

        async def search_memory(self, *args, **kwargs):
            class _Result:
                total_episodes = 10**30
                total_entities = 0
                total_edges = 0
                total_communities = 0

            return _Result()

    monkeypatch.setattr(memory_doctor, "MemoryOps", _Memory)
    status = asyncio.run(
        memory_doctor.collect_memory_status(_Graphiti(), deep=True))
    check = _by_name(status)["semantic_retrieval"]
    assert check["status"] == "error"
    assert check["details"]["episodes"] is None
    assert status["status"] == "error"
    # Plausible totals still pass.
    assert memory_doctor._safe_count(10**12) == 10**12
    assert memory_doctor._safe_count(10**12 + 1) is None
    assert memory_doctor._safe_count(True) is None


def test_safe_text_does_not_scan_past_the_cap():
    start = time.monotonic()
    out = memory_doctor._safe_text("x" * 20_000_000)
    assert out == "x" * 200
    assert time.monotonic() - start < 1.0
    # Cleaning semantics unchanged within the cap.
    assert memory_doctor._safe_text("a\nb\u202ec") == "a?b?c"


def test_garbage_model_names_do_not_attest_ok(monkeypatch):
    class _Config:
        def validate(self):
            return []

        class llm:
            openai_model = ""
            graphiti_openai_model = None
            graphiti_openai_small_model = 123
            embedding_model = "  "
            recall_mode = None

        class memory:
            recall_mode = ""

    monkeypatch.setattr(memory_doctor, "get_config", lambda: _Config())
    status = asyncio.run(memory_doctor.collect_memory_status(_Graphiti()))
    assert _by_name(status)["model_policy"]["status"] == "error"
    assert status["status"] == "error"


def test_raising_config_property_reports_not_crashes(monkeypatch):
    class _Config:
        def validate(self):
            return []

        @property
        def llm(self):
            raise RuntimeError("secret-connection-uri")

    monkeypatch.setattr(memory_doctor, "get_config", lambda: _Config())
    status = asyncio.run(memory_doctor.collect_memory_status(_Graphiti()))
    check = _by_name(status)["model_policy"]
    assert check["status"] == "error"
    assert check["details"] == ["RuntimeError"]
    assert "secret" not in str(status)
