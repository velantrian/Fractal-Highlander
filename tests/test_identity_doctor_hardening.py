"""Identity scope/conflict honesty + memory-doctor bounds and redaction."""
import asyncio
import inspect
import time

import pytest

from core import identity, memory_doctor


class _Res:
    def __init__(self, records):
        self.records = records


def _fake_client(driver):
    class _G:
        pass

    graphiti = _G()
    graphiti.driver = driver

    class _Client:
        async def ensure_ready(self):
            return graphiti

    return lambda: _Client()


class _IdentityDriver:
    def __init__(self, record=None):
        self.record = record or {"other_users": 0, "other_persons": 0, "uuid": "u-1"}
        self.calls = []

    async def execute_query(self, cypher, **params):
        self.calls.append((cypher, params))
        return _Res([self.record])


def test_identity_requires_explicit_name_and_clean_labels(monkeypatch):
    driver = _IdentityDriver()
    monkeypatch.setattr(identity, "get_graphiti_client", _fake_client(driver))
    # No default person: omitting the name is a TypeError, not "Сергей".
    assert inspect.signature(
        identity.ensure_user_identity_entity
    ).parameters["person_name"].default is inspect.Parameter.empty
    for user_id, name in [("", "Велан"), ("   ", "Велан"), ("velan", ""),
                          ("velan", "  "), (None, "Велан"), ("velan", None),
                          ("ve\nlan", "Велан"), ("velan", "x" * 201)]:
        with pytest.raises(ValueError):
            asyncio.run(identity.ensure_user_identity_entity(user_id, name))
    assert driver.calls == []


def test_identity_merge_is_scoped_to_personal_group(monkeypatch):
    driver = _IdentityDriver()
    monkeypatch.setattr(identity, "get_graphiti_client", _fake_client(driver))
    out = asyncio.run(
        identity.ensure_user_identity_entity(" velan ", " Велан ", group_id="personal")
    )
    assert out["linked"] is True and out["entity_uuid"] == "u-1"
    cypher, params = driver.calls[0]
    assert "MERGE (p:Entity {name: $person_name, group_id: $group_id})" in cypher
    assert params == {"user_id": "velan", "person_name": "Велан",
                      "group_id": "personal"}


@pytest.mark.parametrize("record", [
    {"other_users": 1, "other_persons": 0, "uuid": "u-1"},
    {"other_users": 0, "other_persons": 2, "uuid": "u-1"},
])
def test_identity_conflict_raises_instead_of_sharing(monkeypatch, record):
    driver = _IdentityDriver(record)
    monkeypatch.setattr(identity, "get_graphiti_client", _fake_client(driver))
    with pytest.raises(RuntimeError, match="identity conflict"):
        asyncio.run(
            identity.ensure_user_identity_entity("velan", "Велан", group_id="personal")
        )


def test_identity_driver_failure_is_not_silent(monkeypatch):
    class _Boom:
        async def ensure_ready(self):
            raise RuntimeError("db down")

    monkeypatch.setattr(identity, "get_graphiti_client", lambda: _Boom())
    with pytest.raises(RuntimeError, match="db down"):
        asyncio.run(
            identity.ensure_user_identity_entity("velan", "Велан", group_id="personal")
        )


class _DoctorDriver:
    def __init__(self, mode="ok"):
        self.mode = mode

    async def execute_query(self, cypher, **params):
        if self.mode == "hang":
            await asyncio.sleep(30)
        if self.mode == "secret":
            raise RuntimeError("bolt://user:SECRET@host:7687 refused")
        return _Res([{"ok": 1}])


def _graphiti(driver):
    class _G:
        pass

    graphiti = _G()
    graphiti.driver = driver
    return graphiti


def test_doctor_fast_probe_is_time_bounded():
    started = time.monotonic()
    status = asyncio.run(
        memory_doctor.collect_memory_status(
            _graphiti(_DoctorDriver("hang")), timeout_seconds=0.05
        )
    )
    assert time.monotonic() - started < 2
    neo4j = next(c for c in status["checks"] if c["name"] == "neo4j")
    assert neo4j["status"] == "error"
    assert "TimeoutError" in neo4j["details"][0]
    assert status["status"] == "error" and status["writes_performed"] is False


def test_doctor_error_details_do_not_leak_credentials():
    status = asyncio.run(
        memory_doctor.collect_memory_status(_graphiti(_DoctorDriver("secret")))
    )
    assert "SECRET" not in repr(status)
    neo4j = next(c for c in status["checks"] if c["name"] == "neo4j")
    assert neo4j["details"] == ["RuntimeError"]


def test_doctor_rejects_unbounded_timeouts():
    for bad in (0, -1, float("inf"), float("nan"), True, "2", 61):
        with pytest.raises(ValueError):
            asyncio.run(
                memory_doctor.collect_memory_status(
                    _graphiti(_DoctorDriver()), timeout_seconds=bad
                )
            )


def test_doctor_deep_probe_passes_budget_and_bounds_provider(monkeypatch):
    seen = {}

    class _Memory:
        def __init__(self, graphiti, user_id):
            seen["user_id"] = user_id

        async def search_memory(self, query, **kwargs):
            seen.update(kwargs)
            await asyncio.sleep(30)

    monkeypatch.setattr(memory_doctor, "MemoryOps", _Memory)
    started = time.monotonic()
    status = asyncio.run(
        memory_doctor.collect_memory_status(
            _graphiti(_DoctorDriver()), deep=True, deep_timeout_seconds=0.05
        )
    )
    assert time.monotonic() - started < 3
    assert seen["timeout_seconds"] == 0.05 and seen["scopes"] == ["knowledge"]
    probe = next(c for c in status["checks"] if c["name"] == "semantic_retrieval")
    assert probe["status"] == "error" and "TimeoutError" in probe["details"][0]


def test_doctor_config_failure_is_reported_not_raised(monkeypatch):
    def _boom():
        raise RuntimeError("bad env SECRET")

    monkeypatch.setattr(memory_doctor, "get_config", _boom)
    status = asyncio.run(
        memory_doctor.collect_memory_status(_graphiti(_DoctorDriver()))
    )
    assert "SECRET" not in repr(status)
    by_name = {c["name"]: c for c in status["checks"]}
    assert by_name["configuration"]["status"] == "error"
    assert by_name["model_policy"]["status"] == "error"
    assert by_name["neo4j"]["status"] == "ok"
