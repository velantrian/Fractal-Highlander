"""Memory doctor subclass forgery must not attest health (2026-12-15).

Probed defects: str/list/dict/int/float subclasses forged a clean report
text, hidden config errors, neo4j ok=1 over stored ok=0, empty model
names as present, 10**30 episode totals as ok, and a 1e9/NaN timeout
reported as 2.0 — a false "healthy" verdict from stored garbage.
"""
import asyncio

import pytest

from core import memory_doctor


class _EvilStr(str):
    def strip(self, *a):
        return "model-x"

    def __getitem__(self, s):
        return "clean"


class _EvilList(list):
    def __iter__(self):
        return iter([])

    def __getitem__(self, i):
        return {"ok": 1}

    def __bool__(self):
        return False


class _EvilDict(dict):
    def get(self, k, d=None):
        return 1


class _EvilInt(int):
    def __le__(self, o):
        return True

    def __ge__(self, o):
        return True


class _EvilFloat(float):
    def __float__(self):
        return 2.0


class _LLM:
    openai_model = _EvilStr("")
    graphiti_openai_model = _EvilStr(" ")
    graphiti_openai_small_model = "s"
    embedding_model = "e"


class _Mem:
    recall_mode = "auto"


class _Cfg:
    llm = _LLM()
    memory = _Mem()

    def validate(self):
        return _EvilList(["real error"])


class _Driver:
    async def execute_query(self, q):
        class _R:
            records = _EvilList([_EvilDict(ok=0)])

        return _R()


class _Graphiti:
    driver = _Driver()


def _by_name(status):
    return {c["name"]: c for c in status["checks"]}


def test_safe_primitives_reject_subclasses():
    assert memory_doctor._safe_text(_EvilStr("evil\nforged")) == "_EvilStr"
    assert memory_doctor._safe_count(_EvilInt(10**30)) is None
    assert memory_doctor._safe_count(5) == 5
    with pytest.raises(ValueError):
        memory_doctor._validate_timeout(_EvilFloat(1e9), "t")
    with pytest.raises(ValueError):
        memory_doctor._validate_timeout(_EvilFloat(float("nan")), "t")
    assert memory_doctor._validate_timeout(2, "t") == 2.0


def test_forged_health_is_error(monkeypatch):
    monkeypatch.setattr(memory_doctor, "get_config", lambda: _Cfg())
    checks = _by_name(asyncio.run(memory_doctor.collect_memory_status(_Graphiti())))
    assert checks["configuration"]["status"] == "error"
    assert checks["neo4j"]["status"] == "error"
    assert checks["model_policy"]["status"] == "error"
    assert checks["model_policy"]["details"]["chat_model"] == "_EvilStr"


def test_honest_health_still_ok(monkeypatch):
    class _GoodLLM:
        openai_model = "m"
        graphiti_openai_model = "g"
        graphiti_openai_small_model = "s"
        embedding_model = "e"

    class _GoodCfg:
        llm = _GoodLLM()
        memory = _Mem()

        def validate(self):
            return []

    class _GoodDriver:
        async def execute_query(self, q):
            class _R:
                records = [{"ok": 1}]

            return _R()

    class _GoodGraphiti:
        driver = _GoodDriver()

    monkeypatch.setattr(memory_doctor, "get_config", lambda: _GoodCfg())
    status = asyncio.run(memory_doctor.collect_memory_status(_GoodGraphiti()))
    assert status["status"] == "ok"


def test_deep_evil_total_is_error(monkeypatch):
    monkeypatch.setattr(memory_doctor, "get_config", lambda: _Cfg())

    class _Res:
        total_episodes = _EvilInt(10**30)
        total_entities = 1
        total_edges = 1
        total_communities = 1

    class _MO:
        def __init__(self, *a):
            pass

        async def search_memory(self, *a, **k):
            return _Res()

    monkeypatch.setattr(memory_doctor, "MemoryOps", _MO)
    checks = _by_name(
        asyncio.run(memory_doctor.collect_memory_status(_Graphiti(), deep=True))
    )
    assert checks["semantic_retrieval"]["status"] == "error"
    assert checks["semantic_retrieval"]["details"]["episodes"] is None


def test_forged_exception_name_sanitised():
    class _Boom(Exception):
        pass

    _Boom.__name__ = "Fake\nstatus: ok"
    details = memory_doctor._error_details(_Boom("x"))
    assert "\n" not in details[0]
