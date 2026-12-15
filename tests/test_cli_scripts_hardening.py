"""Documented CLI entry points: runnable as documented, exact flags, inert reports."""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.erasure_dry_run import render  # noqa: E402
import scripts.provenance_migration as prov  # noqa: E402


def _report(objects):
    return {"flagged_episodes": 0, "legacy_flagged_objects": objects,
            "reasons": {"LEGACY_FLAG_NOT_MIGRATED": {"objects_hidden_today": 0,
                        "derived_objects_visible_today_that_migration_would_restrict": 0},
                        "AREA_AFTER_MIGRATION": {}, "GROUP_WRITE_PAUSE": "x\nFORGED",
                        "UNKNOWN_LINEAGE_DERIVED_KIND": {"total": 0, "by_group_and_kind": {}},
                        "LINEAGE_GAP": {"total": 0}, "TOMBSTONE_WITHOUT_SEED": {"total": 0}},
            "groups_touched_after_migration": ["g\nFORGED"],
            "groups_untouched_after_migration": [], "migration": "m\nFORGED2"}


def test_render_empty_is_none_and_forgery_inert():
    out = render(_report([]))
    assert "by label/group: none" in out
    assert "\nFORGED" not in out and out.count("\n") == 8


def test_render_bounded():
    out = render(_report([{"label": "E\nF", "grp": "g" * 100000, "n": 1}] * 5000))
    assert len(out) < 30000 and "+4900 more" in out


@pytest.mark.parametrize("argv", [
    ["scripts/graph_analytics_preview.py", "pagerank"],
    ["scripts/provenance_migration.py", "--help"],
    ["scripts/erasure_dry_run.py", "--help"],
])
def test_documented_invocation_works(argv):
    r = subprocess.run([sys.executable, *argv], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("argv", [
    ["scripts/graph_analytics_preview.py", "pagerank", "--mod", "stats"],
    ["scripts/provenance_migration.py", "--app"],  # must never abbreviate into mutation
    ["scripts/erasure_dry_run.py", "--jso"],
])
def test_no_flag_abbreviation(argv):
    r = subprocess.run([sys.executable, *argv], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2


def test_apply_failure_reports_partial_and_stops(monkeypatch, capsys):
    plans = [{"status": "READY", "uuid": "a"}, {"status": "READY", "uuid": "b"},
             {"status": "READY", "uuid": "c"}]

    class FakeClient:
        async def ensure_ready(self):
            return object()

    async def fake_scan(_g):
        return plans

    calls = []

    async def fake_apply(_g, plan):
        calls.append(plan["uuid"])
        if plan["uuid"] == "b":
            raise RuntimeError("secret detail")
        return {**plan, "status": "APPLIED"}

    monkeypatch.setattr(prov, "get_graphiti_client", lambda: FakeClient())
    monkeypatch.setattr(prov, "scan_legacy_derived", fake_scan)
    monkeypatch.setattr(prov, "apply_ready_plan", fake_apply)
    assert asyncio.run(prov.run(True)) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "APPLY_PARTIAL" and out["not_attempted"] == 1
    assert calls == ["a", "b"]  # c never attempted
    assert "secret detail" not in json.dumps(out)
