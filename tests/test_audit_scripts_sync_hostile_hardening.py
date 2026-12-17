"""audit_authorship/audit_group_ids sync-hostile hardening (2026-12-17).

Mirror of analyze_graph fix: sync ensure_ready/execute_query raises,
graphiti.driver / result.records property raises and records `or []`
__bool__ escaped before bounded_await (KeyboardInterrupt/SystemExit),
and dict-subclass records forged attested authorship via __getitem__.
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

SECRET = "SECRET_AUDIT_SYNC"


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"{name}_sync_hostile", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SyncRaiseDriver:
    def execute_query(self, *a, **k):
        raise KeyboardInterrupt(SECRET)


class BadRecords:
    @property
    def records(self):
        raise SystemExit(SECRET)


class AsyncBadRecordsDriver:
    def execute_query(self, *a, **k):
        async def coro():
            return BadRecords()
        return coro()


class BadClient:
    def ensure_ready(self):
        raise KeyboardInterrupt(SECRET)


class BadGraphiti:
    @property
    def driver(self):
        raise SystemExit(SECRET)


def _client_returning(graphiti):
    class C:
        def ensure_ready(self):
            async def coro():
                return graphiti
            return coro()
    return C()


def test_authorship_query_sync_raise_is_clean_runtime_error():
    aa = _load("audit_authorship")
    with pytest.raises(RuntimeError, match="could not be started"):
        asyncio.run(aa._query(SyncRaiseDriver(), "MATCH", 10))


def test_authorship_query_bad_records_property_attests_nothing():
    aa = _load("audit_authorship")
    assert asyncio.run(aa._query(AsyncBadRecordsDriver(), "MATCH", 10)) == []


def test_authorship_ensure_ready_sync_raise(monkeypatch):
    aa = _load("audit_authorship")
    monkeypatch.setattr(aa, "get_graphiti_client", lambda: BadClient())
    with pytest.raises(RuntimeError, match="could not be started"):
        asyncio.run(aa.run_audit())


def test_authorship_driver_property_raise(monkeypatch):
    aa = _load("audit_authorship")
    monkeypatch.setattr(aa, "get_graphiti_client",
                        lambda: _client_returning(BadGraphiti()))
    with pytest.raises(RuntimeError, match="driver is not available"):
        asyncio.run(aa.run_audit())


def test_authorship_forged_record_not_attested(monkeypatch, capsys):
    aa = _load("audit_authorship")

    class Forged(dict):
        def __getitem__(self, k):
            return 999 if k == "cnt" else "FORGED_" + str(k)

    class Driver:
        def execute_query(self, *a, **k):
            async def coro():
                class R:
                    records = [Forged(user_id="honest", group_id="g", cnt=1,
                                       src="s", uuid="u", source="x",
                                       preview="p", name="n")]
                return R()
            return coro()

    class G:
        driver = Driver()

    monkeypatch.setattr(aa, "get_graphiti_client",
                        lambda: _client_returning(G()))
    monkeypatch.setattr(aa, "owner_id", lambda: "owner")
    asyncio.run(aa.run_audit())
    out = capsys.readouterr().out
    assert "FORGED" not in out and "999" not in out
    assert "honest" in out


def _patch_group_client(monkeypatch, client):
    import core.graphiti_client as gc
    monkeypatch.setattr(gc, "get_graphiti_client", lambda: client)


def test_group_ids_ensure_ready_sync_raise(monkeypatch):
    ag = _load("audit_group_ids")
    _patch_group_client(monkeypatch, BadClient())
    with pytest.raises(RuntimeError, match="could not be started"):
        asyncio.run(ag.main())


def test_group_ids_driver_property_raise(monkeypatch):
    ag = _load("audit_group_ids")
    _patch_group_client(monkeypatch, _client_returning(BadGraphiti()))
    with pytest.raises(RuntimeError, match="driver is not available"):
        asyncio.run(ag.main())


def test_group_ids_sync_execute_query_raise(monkeypatch):
    ag = _load("audit_group_ids")

    class G:
        driver = SyncRaiseDriver()

    _patch_group_client(monkeypatch, _client_returning(G()))
    with pytest.raises(RuntimeError, match="could not be started"):
        asyncio.run(ag.main())


def test_group_ids_bad_records_and_hostile_bool(monkeypatch, capsys):
    ag = _load("audit_group_ids")

    class G1:
        driver = AsyncBadRecordsDriver()

    _patch_group_client(monkeypatch, _client_returning(G1()))
    asyncio.run(ag.main())  # (no records), no SystemExit escape
    assert "(no records)" in capsys.readouterr().out

    class HostileBool(list):
        def __bool__(self):
            raise KeyboardInterrupt(SECRET)

    class BoolDriver:
        def execute_query(self, *a, **k):
            async def coro():
                class R:
                    records = HostileBool([{"group_id": "g", "cnt": 1}])
                return R()
            return coro()

    class G2:
        driver = BoolDriver()

    _patch_group_client(monkeypatch, _client_returning(G2()))
    asyncio.run(ag.main())
    assert "'cnt': 1" in capsys.readouterr().out
