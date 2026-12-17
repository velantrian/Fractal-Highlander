"""Memory doctor Record forgery / BaseException escape (2026-12-17).

Probed defects: any duck-typed object with get() -> 1 (including a
forged class claiming __module__ = "neo4j._data") attested neo4j "ok"
over no storage, and sync surfaces (config validate, driver attribute,
execute_query before it returns a coroutine, records property, row
get) raising KeyboardInterrupt/SystemExit escaped verbatim with the
secret-bearing message, bypassing the report. A real driver Record by
exact type identity and an honest dict row still attest.
"""
import asyncio

import pytest

from core import memory_doctor


class _LLM:
    openai_model = graphiti_openai_model = "m"
    graphiti_openai_small_model = embedding_model = "m"


class _Mem:
    recall_mode = "auto"


class _Cfg:
    llm = _LLM()
    memory = _Mem()

    def validate(self):
        return []


@pytest.fixture(autouse=True)
def _cfg(monkeypatch):
    monkeypatch.setattr(memory_doctor, "get_config", lambda: _Cfg())


def _by_name(status):
    return {c["name"]: c for c in status["checks"]}


def _driver_returning(records):
    class _Driver:
        async def execute_query(self, q):
            class _R:
                pass

            r = _R()
            r.records = records
            return r

    class _Graphiti:
        driver = _Driver()

    return _Graphiti()


def _neo4j(graphiti, **kw):
    status = asyncio.run(memory_doctor.collect_memory_status(graphiti, **kw))
    return _by_name(status)["neo4j"]


def test_forged_get_object_is_error():
    class _Forged:
        def get(self, k, d=None):
            return 1

    assert _neo4j(_driver_returning([_Forged()]))["status"] == "error"


def test_fake_neo4j_module_class_is_error():
    class _FakeRecord:
        def get(self, k, d=None):
            return 1

    _FakeRecord.__module__ = "neo4j._data"
    assert _neo4j(_driver_returning([_FakeRecord()]))["status"] == "error"


def test_row_get_baseexception_is_error_not_escape():
    class _Boom:
        def get(self, k, d=None):
            raise KeyboardInterrupt("secret-uri")

    check = _neo4j(_driver_returning([_Boom()]))
    assert check["status"] == "error"


def test_records_property_baseexception_is_error():
    class _Driver:
        async def execute_query(self, q):
            class _R:
                @property
                def records(self):
                    raise SystemExit("secret")

            return _R()

    class _Graphiti:
        driver = _Driver()

    check = _neo4j(_Graphiti())
    assert check["status"] == "error"
    assert "secret" not in str(check)


def test_sync_execute_query_baseexception_is_error():
    class _Driver:
        def execute_query(self, q):
            raise KeyboardInterrupt("secret")

    class _Graphiti:
        driver = _Driver()

    check = _neo4j(_Graphiti())
    assert check["status"] == "error"
    assert "secret" not in str(check)


def test_driver_property_baseexception_is_error():
    class _Graphiti:
        @property
        def driver(self):
            raise SystemExit("secret")

    check = _neo4j(_Graphiti())
    assert check["status"] == "error"
    assert "secret" not in str(check)


def test_config_validate_baseexception_is_error(monkeypatch):
    class _BadCfg(_Cfg):
        def validate(self):
            raise KeyboardInterrupt("secret")

    monkeypatch.setattr(memory_doctor, "get_config", lambda: _BadCfg())
    status = asyncio.run(
        memory_doctor.collect_memory_status(_driver_returning([{"ok": 1}])))
    check = _by_name(status)["configuration"]
    assert check["status"] == "error"
    assert "secret" not in str(check)


def test_honest_dict_and_record_still_attest():
    assert _neo4j(_driver_returning([{"ok": 1}]))["status"] == "ok"
    assert _neo4j(_driver_returning([{"ok": 0}]))["status"] == "error"
    from neo4j._data import Record

    assert _neo4j(_driver_returning([Record((("ok", 1),))]))["status"] == "ok"
    assert _neo4j(_driver_returning([Record((("ok", 0),))]))["status"] == "error"


def test_outer_cancellation_not_swallowed():
    class _Slow:
        async def execute_query(self, q):
            await asyncio.sleep(10)

    class _Graphiti:
        driver = _Slow()

    async def _run():
        task = asyncio.ensure_future(
            memory_doctor.collect_memory_status(_Graphiti()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())
