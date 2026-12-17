"""visualization_export + generate_project_map hostile-logger containment.

Probed 2026-12-17 (HOLES=15/15: 5 raw sites x KeyboardInterrupt/
SystemExit/custom BaseException): raw logger calls let a hostile or
broken logger escape verbatim with its message -- crashing the graph
export instead of returning the honest "No driver"/"node export
failed"/"edge export failed" result, losing the whole project map at
the first unparseable module, and crashing main() after the map was
already written. All 5 sites now go through _safe_log, mirroring
core.embeddings/queries.dedupe_entities. Sync call, no await point:
no genuine cancellation is swallowed.
"""
import asyncio
import importlib.util
import pathlib
import sys

import pytest

from visualization import visualization_export as viz

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_gpm():
    spec = importlib.util.spec_from_file_location(
        "gpm_logger_hardening", ROOT / "scripts" / "generate_project_map.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gpm = _load_gpm()


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError,
        asyncio.CancelledError]


class Hostile:
    def __init__(self, exc):
        self.exc = exc

    def __getattr__(self, name):
        def raiser(*a, **k):
            raise self.exc("SECRET")
        return raiser


class _Result:
    def __init__(self, rows):
        self.rows = rows

    async def list(self):
        return self.rows


class _Session:
    def __init__(self, driver):
        self.driver = driver

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def run(self, query, **params):
        if "[r]" in query:  # edges
            if self.driver.fail_edges:
                raise RuntimeError("edge boom")
            return _Result([])
        if self.driver.fail_nodes:
            raise RuntimeError("node boom")
        return _Result([{"uuid": "n1", "name": "N", "labels": ["Entity"],
                         "group_id": "g", "summary": "s"}])


class _Driver:
    def __init__(self, fail_nodes=False, fail_edges=False):
        self.fail_nodes = fail_nodes
        self.fail_edges = fail_edges

    def session(self):
        return _Session(self)


class _G:
    def __init__(self, driver):
        self.driver = driver


@pytest.mark.parametrize("exc", EXCS)
def test_viz_no_driver_result_not_masked(monkeypatch, exc):
    monkeypatch.setattr(viz, "logger", Hostile(exc))
    out = asyncio.run(viz.export_graph_for_vis(_G(None)))
    assert out["error"] == "No driver"
    assert out["nodes"] == [] and out["edges"] == []


@pytest.mark.parametrize("exc", EXCS)
def test_viz_node_failure_result_not_masked(monkeypatch, exc):
    monkeypatch.setattr(viz, "logger", Hostile(exc))
    out = asyncio.run(viz.export_graph_for_vis(_G(_Driver(fail_nodes=True))))
    assert out["error"] == "node export failed"


@pytest.mark.parametrize("exc", EXCS)
def test_viz_edge_failure_result_not_masked(monkeypatch, exc):
    monkeypatch.setattr(viz, "logger", Hostile(exc))
    out = asyncio.run(viz.export_graph_for_vis(_G(_Driver(fail_edges=True))))
    assert out["error"] == "edge export failed"
    assert len(out["nodes"]) == 1  # good nodes survive the edge failure


@pytest.mark.parametrize("exc", EXCS)
def test_project_map_survives_bad_module(monkeypatch, exc, tmp_path):
    monkeypatch.setattr(gpm, "logger", Hostile(exc))
    (tmp_path / "bad.py").write_text("def broken(:\n", encoding="utf-8")
    (tmp_path / "good.py").write_text('"""g."""\nX = 1\n', encoding="utf-8")
    result = gpm.analyze_project(tmp_path)
    assert result["skipped_files"] == 1
    assert [s["path"] for s in result["structure"]] == ["good.py"]


@pytest.mark.parametrize("exc", EXCS)
def test_project_map_main_completes(monkeypatch, exc, tmp_path):
    monkeypatch.setattr(gpm, "logger", Hostile(exc))
    (tmp_path / "good.py").write_text('"""g."""\nX = 1\n', encoding="utf-8")
    out = tmp_path / "map.json"
    monkeypatch.setattr(sys, "argv",
                        ["gpm", "--root", str(tmp_path), "--output", str(out)])
    gpm.main()  # final info log must not crash a completed write
    assert out.exists()


def test_no_raw_logger_sites_left():
    for rel in ("visualization/visualization_export.py",
                "scripts/generate_project_map.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        for level in ("debug", "info", "warning", "error", "exception",
                      "critical"):
            assert f"logger.{level}(" not in src, (rel, level)
