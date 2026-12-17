"""Diagnostics env/count hardening (2026-12-15 autonomous pass).

The shared _diagnostics.neo4j_driver_from_env read env directly and
bypassed core.config's invisible-credential rejection: an invisible-only
password counted as set, an invisible suffix minted a different URI than
the operator sees, a newline user passed. Counts printed raw attested
True->1, 1.9->1, -5, 10**30 and a 500% bridge share; analyze/audit
queries had no timeout and unbounded record iteration.
"""
import asyncio
import importlib.util
import itertools
import pathlib
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from _diagnostics import (bounded_rows, clean_env_value, count_text,  # noqa: E402
                          neo4j_driver_from_env, safe_count)

BLANK = "⠀"          # braille blank
TAG = "\U000e0041"        # language tag char (Cf)
VS = "️"              # variation selector
PUA = ""          # private use (Co)
NONCHAR = "￾"        # noncharacter (Cn)


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("value", [
    BLANK, "́", PUA, NONCHAR, "neo4j" + BLANK, "neo4j" + TAG,
    "neo4j" + VS, "neo4j\nFAKE", "bolt://h:7687" + BLANK, "", "   ",
    None, 42, b"neo4j",
])
def test_clean_env_value_refuses_invisible_identity(value):
    assert clean_env_value(value) is None


@pytest.mark.parametrize("value,expected", [
    ("bolt://localhost:7687", "bolt://localhost:7687"),
    ("  neo4j  ", "neo4j"),
    ("Велан", "Велан"),
    ("café", "café"),       # combining after a base is visible
    ("p@ss🔑word", "p@ss🔑word"),
])
def test_clean_env_value_keeps_legit(value, expected):
    assert clean_env_value(value) == expected


def test_password_keeps_spaces_but_not_invisible():
    assert clean_env_value(" secret ", strip=False) == " secret "
    assert clean_env_value("   ", strip=False) is None
    assert clean_env_value("secret" + BLANK, strip=False) is None


def _fake_neo4j(monkeypatch, captured):
    fake = types.ModuleType("neo4j")

    class _GD:
        @staticmethod
        def driver(uri, auth=None, **kw):
            captured.update(uri=uri, auth=auth, kw=kw)
            return "DRIVER"

    fake.GraphDatabase = _GD
    monkeypatch.setitem(sys.modules, "neo4j", fake)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False,
                        raising=False)


@pytest.mark.parametrize("env", [
    {"NEO4J_URI": "bolt://localhost:7687", "NEO4J_USER": "neo4j",
     "NEO4J_PASSWORD": BLANK},
    {"NEO4J_URI": "bolt://localhost:7687" + BLANK, "NEO4J_USER": "neo4j",
     "NEO4J_PASSWORD": "secret"},
    {"NEO4J_URI": "bolt://localhost:7687", "NEO4J_USER": "neo4j\nFAKE",
     "NEO4J_PASSWORD": "secret"},
    {"NEO4J_URI": "bolt://localhost:7687", "NEO4J_USER": "́",
     "NEO4J_PASSWORD": "secret"},
    {"NEO4J_URI": "bolt://localhost:7687", "NEO4J_USER": "neo4j",
     "NEO4J_PASSWORD": "secret" + TAG},
])
def test_driver_from_env_refuses_invisible_credentials(monkeypatch, env):
    captured = {}
    _fake_neo4j(monkeypatch, captured)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(SystemExit):
        neo4j_driver_from_env()
    assert captured == {}


def test_driver_from_env_legit_bounded_acquisition(monkeypatch):
    captured = {}
    _fake_neo4j(monkeypatch, captured)
    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", " secret ")
    assert neo4j_driver_from_env() == "DRIVER"
    assert captured["uri"] == "bolt://localhost:7687"
    assert captured["auth"] == ("neo4j", " secret ")
    assert captured["kw"]["connection_acquisition_timeout"] == 30.0


@pytest.mark.parametrize("value", [True, 1.9, "7", -5, 10 ** 30,
                                   float("nan"), None, "5\n=== FAKE ==="])
def test_safe_count_refuses_forged(value):
    assert safe_count(value) is None
    assert count_text(value) == "?"


@pytest.mark.parametrize("value", [0, 1, 123456, 10 ** 15])
def test_safe_count_keeps_real(value):
    assert safe_count(value) == value
    assert count_text(value) == str(value)


def test_bounded_rows_caps_endless_and_says_truncated():
    rows, truncated = bounded_rows(itertools.repeat({"x": 1}), 5)
    assert len(rows) == 5 and truncated
    rows, truncated = bounded_rows([1, 2, 3], 5)
    assert rows == [1, 2, 3] and not truncated
    assert bounded_rows(None, 5) == ([], False)
    assert bounded_rows("abc", 5) == ([], False)
    assert bounded_rows({"a": 1}, 5) == ([], False)


def test_graph_health_count_and_percentage(monkeypatch, capsys):
    for k in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    gh = _load("graph_health.py", "graph_health_env_count")

    class _Result:
        def __init__(self, value):
            self.value = value

        def single(self):
            return None if self.value is None else [self.value]

    class _Session:
        def __init__(self, value):
            self.value = value

        def run(self, query):
            return _Result(self.value)

    for forged in (True, 1.9, "7", -5, 10 ** 30, None):
        assert gh._count(_Session(forged), "q") is None
    assert gh._count(_Session(42), "q") == 42

    # Forged counters: bridged (50) > entities (10) attests no 500%.
    counts = iter([10, 3, 4, 2, 50])

    class _FullSession:
        def run(self, query):
            # run_read_query wraps Cypher in a neo4j Query (timeout bound)
            text = getattr(query, "text", query)
            if "RETURN count" in text:
                return _Result(next(counts))
            return iter([])

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _Driver:
        def session(self, default_access_mode=None):
            assert default_access_mode == "READ"
            return _FullSession()

        def close(self):
            pass

    monkeypatch.setattr(gh, "neo4j_driver_from_env", lambda: _Driver())
    gh.run_health_check()
    out = capsys.readouterr().out
    assert "500" not in out and "percentage unknown" in out
    assert "Entities: 10" in out


def test_analyze_query_timeout_and_cap(monkeypatch, capsys):
    for k in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    ag = _load("analyze_graph.py", "analyze_graph_env_count")
    monkeypatch.setattr(ag, "_TIMEOUT_S", 0.05)

    class _HungDriver:
        async def execute_query(self, cypher):
            await asyncio.sleep(10)

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(ag._query(_HungDriver(), "q", 5))

    class _EndlessDriver:
        async def execute_query(self, cypher):
            return types.SimpleNamespace(
                records=itertools.repeat({"label": "E", "count": 1}))

    rows = asyncio.run(ag._query(_EndlessDriver(), "q", 5))
    assert len(rows) == 5
    assert "more rows" in capsys.readouterr().out
