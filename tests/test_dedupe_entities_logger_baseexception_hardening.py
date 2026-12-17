"""Hostile logger in queries/dedupe_entities: logging must never mask the
outcome it merely reports (fetch result, merge write, dedupe stats,
main dry-run report / apply-disabled refusal)."""
import asyncio

import pytest

from queries import dedupe_entities as de

SECRET = "dedupe-secret-probe"


class Boom(BaseException):
    pass


EXC = [KeyboardInterrupt(SECRET), SystemExit(SECRET), Boom(SECRET),
       asyncio.CancelledError(SECRET), RuntimeError(SECRET)]


class _Result:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, handler):
        self.handler = handler

    async def execute_query(self, query, **params):
        return _Result(self.handler(query, params))


class _Hostile:
    def __init__(self, exc):
        self.exc = exc

    def warning(self, *a, **k):
        raise self.exc

    def info(self, *a, **k):
        raise self.exc


def _entity(uuid):
    return {"uuid": uuid, "name": "Graphiti",
            "normalized_name": "graphiti", "group_id": "personal"}


@pytest.mark.parametrize("exc", EXC, ids=lambda e: type(e).__name__)
def test_fetch_result_survives_hostile_logger(monkeypatch, exc):
    monkeypatch.setattr(de, "logger", _Hostile(exc))
    rows = [{"uuid": "a", "name": "Graphiti", "group_id": "personal"},
            {"uuid": None, "name": "Graphiti", "group_id": "personal"}]
    entities = asyncio.run(de.fetch_entities(_Driver(lambda q, p: rows)))
    assert [e["uuid"] for e in entities] == ["a"]


@pytest.mark.parametrize("exc", EXC, ids=lambda e: type(e).__name__)
def test_merge_losses_warning_never_aborts_write(monkeypatch, exc):
    monkeypatch.setattr(de, "logger", _Hostile(exc))

    def handler(q, p):
        if "UNWIND" in q:
            return [{"uuid": "dup", "summary": ["bad"], "tags": []},
                    {"uuid": "master", "summary": "real", "tags": []}]
        return [{"updated": 1}]

    report = asyncio.run(de.merge_entity_properties(
        _Driver(handler), ["dup"], "master", group_id="personal"))
    assert report["summaries_dropped"] == 1


@pytest.mark.parametrize("exc", EXC, ids=lambda e: type(e).__name__)
def test_deduplicate_stats_survive_hostile_logger(monkeypatch, exc):
    monkeypatch.setattr(de, "logger", _Hostile(exc))

    def handler(q, p):
        if "UNWIND" in q:
            return [{"uuid": "a", "summary": "s1", "tags": []},
                    {"uuid": "b", "summary": "s2", "tags": []}]
        if "from_count" in q:
            return [{"from_count": 1, "to_count": 1}]
        if "AS moved" in q:
            return [{"moved": 0}]
        if "SET" in q:
            return [{"updated": 1}]
        if "DELETE" in q:
            return [{"deleted": 0}]
        return []

    stats = asyncio.run(de.deduplicate_entities(
        _Driver(handler), [_entity("a"), _entity("b")],
        allow_mutation=True))
    assert stats["duplicates_found"] == 1
    assert stats["entities_merged"] == 1


@pytest.mark.parametrize("exc", EXC, ids=lambda e: type(e).__name__)
def test_main_report_and_refusal_survive_hostile_logger(monkeypatch, exc):
    monkeypatch.setattr(de, "logger", _Hostile(exc))

    class FakeClient:
        driver = _Driver(lambda q, p: [
            {"uuid": "a", "name": "Graphiti", "group_id": "personal"}])

        async def ensure_ready(self):
            return self

    monkeypatch.setattr(de, "get_graphiti_client", lambda: FakeClient())
    asyncio.run(de.main(dry_run=True))  # report log must not mask success
    with pytest.raises(RuntimeError) as err:
        asyncio.run(de.main(dry_run=False))
    assert SECRET not in str(err.value)


def test_honest_logger_still_called(monkeypatch):
    calls = []

    class Honest:
        def warning(self, *a, **k):
            calls.append(a)

        def info(self, *a, **k):
            calls.append(a)

    monkeypatch.setattr(de, "logger", Honest())
    rows = [{"uuid": "a", "name": "Graphiti", "group_id": "personal"},
            {"uuid": None, "name": "Graphiti", "group_id": "personal"}]
    asyncio.run(de.fetch_entities(_Driver(lambda q, p: rows)))
    assert len(calls) == 1
