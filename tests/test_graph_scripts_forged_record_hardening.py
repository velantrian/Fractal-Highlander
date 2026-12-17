"""analyze_graph/graph_health forged-record hardening (2026-12-17 probe).

Raw isinstance(labels/groups) consulted a hostile __class__
(KeyboardInterrupt+secret escaped), dict/list subclass records forged
attested labels/counts via __getitem__, sync execute_query /
ensure_ready / graphiti.driver / result.records raises escaped before
bounded_await, and driver.close() in finally replaced the report.
"""
import asyncio
import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

SECRET = "SECRET_XYZ"


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"{name}_forged_record", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class HostileClass:
    @property
    def __class__(self):
        raise KeyboardInterrupt(SECRET)


class ForgedLabels(list):
    def __bool__(self):
        return True

    def __getitem__(self, i):
        return "FORGED_LABEL"


class ForgedRecord(dict):
    def __getitem__(self, k):
        return 7 if k == "count" else "FORGED_RECORD"


def _run_ag(monkeypatch, capsys, rows_seq):
    ag = _load("analyze_graph")
    seq = iter(rows_seq)

    async def fake_query(driver, cypher, cap):
        return next(seq)

    class G:
        driver = object()

        async def ensure_ready(self):
            return self

    monkeypatch.setattr(ag, "_query", fake_query)
    monkeypatch.setattr(ag, "get_graphiti_client", lambda: G())
    asyncio.run(ag.analyze_graph())
    return capsys.readouterr().out


def test_ag_hostile_and_forged_labels(monkeypatch, capsys):
    for labels in (HostileClass(), ForgedLabels(["Real"])):
        out = _run_ag(monkeypatch, capsys, [[], [], [], [
            {"user_id": "u", "rel": "R", "labels": labels,
             "name": "n", "count": 1}], []])
        assert SECRET not in out and "FORGED" not in out


def test_ag_forged_record_and_honest(monkeypatch, capsys):
    out = _run_ag(monkeypatch, capsys,
                  [[ForgedRecord(label="Real", count=1)], [], [], [], []])
    assert "Real: 1" in out and "FORGED" not in out
    out = _run_ag(monkeypatch, capsys,
                  [[{"label": "Entity", "count": 3}], [], [],
                   [{"user_id": "u", "rel": "R", "labels": ["Entity"],
                     "name": "n", "count": 1}], []])
    assert "Entity: 3" in out


def test_ag_sync_raises_clean():
    ag = _load("analyze_graph")

    class SyncRaise:
        def execute_query(self, cypher):
            raise KeyboardInterrupt(SECRET)

    with pytest.raises(RuntimeError, match="could not be started"):
        asyncio.run(ag._query(SyncRaise(), "q", 5))

    class HostileRecords:
        @property
        def records(self):
            raise KeyboardInterrupt(SECRET)

    class Driver:
        async def execute_query(self, cypher):
            return HostileRecords()

    assert asyncio.run(ag._query(Driver(), "q", 5)) == []


def test_ag_hostile_driver_attr(monkeypatch):
    ag = _load("analyze_graph")

    class G:
        @property
        def driver(self):
            raise KeyboardInterrupt(SECRET)

        async def ensure_ready(self):
            return self

    monkeypatch.setattr(ag, "get_graphiti_client", lambda: G())
    with pytest.raises(RuntimeError, match="not available"):
        asyncio.run(ag.analyze_graph())


class _Res:
    def __init__(self, value=None, rows=None):
        self.value, self.rows = value, rows or []

    def single(self):
        return None if self.value is None else [self.value]

    def __iter__(self):
        return iter(self.rows)


_COUNTS = [_Res(10), _Res(3), _Res(4), _Res(2), _Res(5)]


def _run_gh(monkeypatch, capsys, results, close=None):
    gh = _load("graph_health")
    seq = iter(results)

    class Sess:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Drv:
        def close(self):
            if close:
                close()

    monkeypatch.setattr(gh, "neo4j_driver_from_env", lambda: Drv())
    monkeypatch.setattr(gh, "read_session", lambda d: Sess())
    monkeypatch.setattr(gh, "run_read_query", lambda s, q: next(seq))
    gh.run_health_check()
    return capsys.readouterr().out


def test_gh_hostile_groups_and_forged_record(monkeypatch, capsys):
    for row in ({"name": "n", "group_id": "g", "degree": 1,
                 "connected_groups": HostileClass()},
                ForgedRecord(name="Real", group_id="g", degree=1,
                             connected_groups=["x"])):
        out = _run_gh(monkeypatch, capsys,
                      _COUNTS + [_Res(rows=[row]), _Res(rows=[])])
        assert SECRET not in out and "FORGED" not in out
        assert "Entities: 10" in out


def test_gh_count_forged_list_and_hostile_close(monkeypatch, capsys):
    gh = _load("graph_health")

    class ForgedList(list):
        def __getitem__(self, i):
            return 999999

    class R:
        def single(self):
            return ForgedList([5])

    monkeypatch.setattr(gh, "run_read_query", lambda s, q: R())
    assert gh._count(object(), "q") == 5

    def bad_close():
        raise KeyboardInterrupt(SECRET)

    out = _run_gh(monkeypatch, capsys,
                  _COUNTS + [_Res(rows=[]), _Res(rows=[])],
                  close=bad_close)
    assert "Entities: 10" in out and SECRET not in out
