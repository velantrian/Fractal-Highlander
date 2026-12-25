"""debug_memory_test hostile-result hardening (2026-12-17).

The script trusted search/context/driver results whole: raising
properties, hostile __format__/__bool__, huge-int counts, dict-subclass
records forging group_id/summary/cnt, and sync execute_query/
ensure_ready raises all escaped or attested forged values (probe
13/14 holes). Results now go through safe_attr/count_text/inert/
record_value and a plain-capped context text; sync starts fail as a
clean RuntimeError (analyze_graph/debug_chat mirror).
"""
import asyncio
import importlib.util
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

SECRET = "SECRET_XYZ"


def _load(monkeypatch, state):
    class FakeMemory:
        def __init__(self, graphiti, owner):
            pass

        async def search_memory(self, query, **kwargs):
            return state["search"]

        async def build_context_for_query(self, query, **kwargs):
            return state["ctx"]

    gc = types.ModuleType("core.graphiti_client")
    gc.get_graphiti_client = lambda: state["client"]()
    mo = types.ModuleType("core.memory_ops")
    mo.MemoryOps = FakeMemory
    monkeypatch.setitem(sys.modules, "core.graphiti_client", gc)
    monkeypatch.setitem(sys.modules, "core.memory_ops", mo)
    spec = importlib.util.spec_from_file_location(
        "debug_memory_hostile", SCRIPTS / "debug_memory_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.TEST_QUERIES = ["q"]
    mod.ENTITIES_TO_CHECK = ["E"]
    return mod


def _ctx(text="hi", tok=5):
    return types.SimpleNamespace(text=text, token_estimate=tok)


def _search(ep=1, en=2):
    return types.SimpleNamespace(total_episodes=ep, total_entities=en)


class _EvilFmt:
    def __format__(self, spec=""):
        raise KeyboardInterrupt(SECRET)


def _run_search(monkeypatch, capsys, search, ctx):
    mod = _load(monkeypatch, {"search": search, "ctx": ctx})
    asyncio.run(mod.debug_memory_search(object()))
    return capsys.readouterr().out


def test_honest_search_output_unchanged(monkeypatch, capsys):
    out = _run_search(monkeypatch, capsys, _search(3, 4), _ctx("hello", 7))
    assert "3 episodes, 4 entities" in out
    assert "5 chars, 7 tokens" in out


def test_raising_total_property_attests_absent(monkeypatch, capsys):
    class Evil:
        total_entities = 2

        @property
        def total_episodes(self):
            raise KeyboardInterrupt(SECRET)

    out = _run_search(monkeypatch, capsys, Evil(), _ctx())
    assert SECRET not in out and "? episodes" in out


def test_hostile_count_format_and_huge_token(monkeypatch, capsys):
    out = _run_search(monkeypatch, capsys, _search(_EvilFmt()),
                      _ctx(tok=10 ** 100000))
    assert SECRET not in out and "? episodes" in out and len(out) < 1000


def test_evil_str_text_and_raising_text_property(monkeypatch, capsys):
    class EvilStr(str):
        def __bool__(self):
            raise KeyboardInterrupt(SECRET)

    out = _run_search(monkeypatch, capsys, _search(), _ctx(EvilStr("hello")))
    assert SECRET not in out and "5 chars" in out

    class EvilCtx:
        token_estimate = 1

        @property
        def text(self):
            raise SystemExit(SECRET)

    out = _run_search(monkeypatch, capsys, _search(), EvilCtx())
    assert SECRET not in out and "0 chars" in out


def _driver_graphiti(driver):
    return types.SimpleNamespace(driver=driver)


def test_raising_driver_property_clean_error(monkeypatch):
    class Evil:
        @property
        def driver(self):
            raise KeyboardInterrupt(SECRET)

    mod = _load(monkeypatch, {})
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(mod.debug_neo4j_entities(Evil()))
    assert SECRET not in str(exc.value)


def test_sync_execute_query_and_records_property(monkeypatch):
    class SyncDriver:
        def execute_query(self, *a, **k):
            raise KeyboardInterrupt(SECRET)

    mod = _load(monkeypatch, {})
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(mod.debug_neo4j_entities(_driver_graphiti(SyncDriver())))
    assert SECRET not in str(exc.value)

    class EvilResult:
        @property
        def records(self):
            raise SystemExit(SECRET)

    class RecDriver:
        async def execute_query(self, *a, **k):
            return EvilResult()

    asyncio.run(mod.debug_neo4j_entities(_driver_graphiti(RecDriver())))


def test_forged_record_and_hostile_cnt(monkeypatch, capsys):
    class ForgedDict(dict):
        def __getitem__(self, key):
            return SECRET

    class RowDriver:
        async def execute_query(self, *a, **k):
            return types.SimpleNamespace(records=[
                ForgedDict(group_id="real", summary="s", cnt=_EvilFmt())])

    mod = _load(monkeypatch, {})
    asyncio.run(mod.debug_neo4j_entities(_driver_graphiti(RowDriver())))
    out = capsys.readouterr().out
    assert SECRET not in out and "real" in out


def test_main_sync_client_raises_clean(monkeypatch):
    def bad_client():
        raise KeyboardInterrupt(SECRET)

    mod = _load(monkeypatch, {"client": bad_client})
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(mod.main())
    assert SECRET not in str(exc.value)

    class SyncEnsure:
        def ensure_ready(self):
            raise SystemExit(SECRET)

    mod = _load(monkeypatch, {"client": lambda: SyncEnsure()})
    with pytest.raises(RuntimeError) as exc:
        asyncio.run(mod.main())
    assert SECRET not in str(exc.value)
