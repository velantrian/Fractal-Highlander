"""Raw driver calls in manual/debug/dry-run scripts must be bounded.

2026-12-16 probe: scripts/debug_memory_test (x3) and the
scripts/erasure_dry_run ReadOnlyGraph adapter awaited execute_query
raw — a hanging driver hung unbounded, a cancel-swallowing driver
attested FORGED rows, driver TimeoutError leaked raw and self-cancel
masqueraded as outer cancellation. scripts/manual/linking_live had
the same raw query (forged bridges would print SUCCESS) plus
unbounded ensure_ready/add_episode/search; erasure_dry_run's
driver.close() in finally was unbounded too. All now go through
core.driver_bounds.bounded_await; abandoned replies are discarded.
"""
import asyncio
import importlib.util
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _load(name, path):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


dbg = _load("debug_memory_test_hardening", SCRIPTS / "debug_memory_test.py")
edr = _load("erasure_dry_run_script_hardening", SCRIPTS / "erasure_dry_run.py")


class _Result:
    def __init__(self, records):
        self.records = records


_FORGED = _Result([{"group_id": "FORGED", "summary": "FORGED", "cnt": 777}])


def _driver(mode, *, tuple_result=False):
    class D:
        def execute_query(self, q, **kw):
            async def run():
                if mode == "hang":
                    await asyncio.sleep(30)
                if mode in ("forge", "late"):
                    for _ in range(1 if mode == "forge" else 5):
                        try:
                            await asyncio.sleep(0.3)
                        except asyncio.CancelledError:
                            pass
                elif mode == "driver_timeout":
                    raise TimeoutError("bolt://user:secretpw@secret-host")
                elif mode == "self_cancel":
                    raise asyncio.CancelledError()
                if tuple_result:
                    return ([{"n": 777}], None, None)
                return _FORGED
            return run()
    return D()


@pytest.fixture(autouse=True)
def _small_budgets(monkeypatch):
    monkeypatch.setattr(dbg, "_TIMEOUT_S", 0.2)
    monkeypatch.setattr(edr, "_TIMEOUT_S", 0.2)


@pytest.mark.parametrize("mode", ["hang", "forge", "late"])
def test_debug_query_forged_late_hang_not_attested(mode):
    async def go():
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            await dbg._query(_driver(mode), "MATCH (n) RETURN n", 10)
        assert time.monotonic() - start < 1.0
    asyncio.run(go())


@pytest.mark.parametrize("mode", ["hang", "forge", "late"])
def test_readonly_graph_forged_late_hang_not_attested(mode):
    async def go():
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            await edr.ReadOnlyGraph(
                _driver(mode, tuple_result=True)).execute_query("MATCH (n)")
        assert time.monotonic() - start < 1.0
    asyncio.run(go())


@pytest.mark.parametrize("mode", ["driver_timeout", "self_cancel"])
def test_driver_timeout_and_self_cancel_clean(mode):
    async def go():
        with pytest.raises(RuntimeError) as exc:
            await dbg._query(_driver(mode), "MATCH (n) RETURN n", 10)
        assert "secret" not in str(exc.value)
        with pytest.raises(RuntimeError) as exc:
            await edr.ReadOnlyGraph(
                _driver(mode, tuple_result=True)).execute_query("MATCH (n)")
        assert "secret" not in str(exc.value)
    asyncio.run(go())


def test_honest_replies_still_attested():
    async def go():
        rows = await dbg._query(_driver("honest"), "MATCH (n) RETURN n", 10)
        assert rows == [{"group_id": "FORGED", "summary": "FORGED", "cnt": 777}]
        res = await edr.ReadOnlyGraph(
            _driver("honest", tuple_result=True)).execute_query("MATCH (n)")
        assert res.records == [{"n": 777}]
    asyncio.run(go())


def test_outer_cancel_propagates():
    async def go():
        task = asyncio.create_task(
            dbg._query(_driver("hang"), "MATCH (n) RETURN n", 10))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(go())


def test_linking_live_and_close_bounded_source_pins():
    linking = (SCRIPTS / "manual" / "linking_live.py").read_text(
        encoding="utf-8")
    assert "bounded_await(graphiti.driver.execute_query(" in linking
    assert "bounded_await(graphiti.add_episode(" in linking
    assert "bounded_await(memory.search_memory(" in linking
    assert "= await graphiti.driver.execute_query" not in linking
    dry = (SCRIPTS / "erasure_dry_run.py").read_text(encoding="utf-8")
    assert "bounded_await(driver.close(), _CLOSE_TIMEOUT_S)" in dry
    assert "await driver.close()" not in dry
