"""Cancel-swallowing driver/provider must not attest forged/late
script or benchmark results.

2026-12-16 probe: scripts/analyze_graph, audit_authorship,
audit_group_ids and diagnose used asyncio.wait_for, benchmarks
_timed likewise, and backfill_episode_embeddings left
ensure_ready/fetch/update/final-count entirely unbounded. A driver
swallowing CancelledError attested FORGED rows at the 0.2s budget
and LATE at 1.4s (7x), the benchmark counted the forged result as
a timed success, a driver-raised TimeoutError leaked/masqueraded
as budget expiry, a self-cancel masqueraded as caller
cancellation, and a hung backfill fetch ran 12s with no bound (a
forged batch would have been sent to the external embedder, a
forged final count could attest 100% coverage). bounded_await
(core; local mirror in standalone benchmarks) discards the
abandoned call; only real budget expiry reads as TimeoutError.
"""
import asyncio
import importlib.util
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _load(name):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ag = _load("analyze_graph")
aa = _load("audit_authorship")
bf = _load("backfill_episode_embeddings")
from benchmarks import benchmark as bm  # noqa: E402


class _Result:
    def __init__(self, records):
        self.records = records


_FORGED = _Result([{"label": "FORGED", "count": 777}])


def _driver(mode):
    class D:
        def execute_query(self, q, **kw):
            async def run():
                if mode == "forge":
                    try:
                        await asyncio.sleep(0.3)
                    except asyncio.CancelledError:
                        pass
                    return _FORGED
                if mode == "late":
                    for _ in range(5):
                        try:
                            await asyncio.sleep(0.3)
                        except asyncio.CancelledError:
                            pass
                    return _FORGED
                if mode == "driver_timeout":
                    raise TimeoutError("driver-internal secret-ish")
                if mode == "self_cancel":
                    raise asyncio.CancelledError()
                return _FORGED
            return run()
    return D()


@pytest.fixture(autouse=True)
def _small_budgets(monkeypatch):
    monkeypatch.setattr(ag, "_TIMEOUT_S", 0.2)
    monkeypatch.setattr(aa, "_TIMEOUT_S", 0.2)
    monkeypatch.setattr(bf, "DRIVER_TIMEOUT_S", 0.2)


@pytest.mark.parametrize("mode", ["forge", "late"])
@pytest.mark.parametrize("mod", [ag, aa], ids=["analyze", "audit_auth"])
def test_script_query_forged_late_not_attested(mod, mode):
    async def go():
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            await mod._query(_driver(mode), "MATCH (n) RETURN n", 10)
        assert time.monotonic() - start < 1.0
    asyncio.run(go())


@pytest.mark.parametrize("mod", [ag, aa], ids=["analyze", "audit_auth"])
def test_script_query_driver_timeout_and_self_cancel(mod):
    async def go():
        with pytest.raises(RuntimeError, match="raised TimeoutError"):
            await mod._query(_driver("driver_timeout"), "MATCH (n) RETURN n", 10)
        with pytest.raises(RuntimeError, match="cancelled"):
            await mod._query(_driver("self_cancel"), "MATCH (n) RETURN n", 10)
        rows = await mod._query(_driver("honest"), "MATCH (n) RETURN n", 10)
        assert rows == [{"label": "FORGED", "count": 777}]
    asyncio.run(go())


@pytest.mark.parametrize("mode,error", [
    ("forge", "TimeoutError"), ("late", "TimeoutError"),
    ("driver_timeout", "RuntimeError"), ("self_cancel", "RuntimeError"),
])
def test_benchmark_timed_never_counts_forged_success(mode, error):
    async def go():
        async def op():
            return await _driver(mode).execute_query("x")
        start = time.monotonic()
        elapsed, err = await bm._timed(op, timeout_s=0.2)
        assert elapsed is None and err == error
        assert time.monotonic() - start < 1.0
    asyncio.run(go())


def test_benchmark_timed_honest_and_outer_cancel():
    async def go():
        async def op():
            return await _driver("honest").execute_query("x")
        elapsed, err = await bm._timed(op, timeout_s=0.2)
        assert elapsed is not None and err is None

        async def hang():
            await asyncio.sleep(10)
        task = asyncio.ensure_future(bm._timed(hang, timeout_s=5))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(go())


def test_backfill_hung_fetch_bounded(monkeypatch):
    class FakeGraphiti:
        driver = _driver("late")

    class FakeClient:
        async def ensure_ready(self):
            return FakeGraphiti()

    monkeypatch.setattr(bf, "get_graphiti_client", lambda: FakeClient())

    async def go():
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            await bf.backfill_embeddings()
        assert time.monotonic() - start < 1.0
    asyncio.run(go())


def test_no_wait_for_left_in_scripts_or_benchmarks():
    for path in list(SCRIPTS.glob("*.py")) + [ROOT / "benchmarks" / "benchmark.py"]:
        src = path.read_text(encoding="utf-8")
        assert "asyncio.wait_for(" not in src, path.name
