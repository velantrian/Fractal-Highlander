"""scripts/provenance_migration: report serialisation must never call user code.

json.dumps(default=str) let hostile __str__/tzinfo, huge ints and cycles
escape after --apply had written (partial report died, retry could
duplicate), dict/list subclass hooks forged attested plans, a dict
subclass get() forged READY over BLOCKED, and NaN left as invalid JSON
(probed 2026-12-17, HOLES=10/13). Honest plans stay byte-identical.
"""
import asyncio
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import scripts.provenance_migration as prov  # noqa: E402

SECRET = "SECRET-LEAK-1045"


class _FakeClient:
    async def ensure_ready(self):
        return object()


def _run(monkeypatch, capsys, plans, apply=False, apply_fn=None):
    calls = []

    async def fake_scan(_g):
        return plans

    async def fake_apply(_g, plan):
        calls.append(plan)
        if apply_fn is not None:
            return await apply_fn(plan)
        return {**plan, "status": "APPLIED"}

    monkeypatch.setattr(prov, "get_graphiti_client", lambda: _FakeClient())
    monkeypatch.setattr(prov, "scan_legacy_derived", fake_scan)
    monkeypatch.setattr(prov, "apply_ready_plan", fake_apply)
    rc = asyncio.run(prov.run(apply))
    out = capsys.readouterr().out
    return rc, json.loads(out), out, calls


def _hostile(exc_type):
    class H:
        def __str__(self):
            raise exc_type(SECRET)

    return H()


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit, RuntimeError])
def test_hostile_str_value_degrades_to_placeholder(monkeypatch, capsys, exc_type):
    rc, report, out, _ = _run(
        monkeypatch, capsys, [{"status": "READY", "uuid": "a", "x": _hostile(exc_type)}])
    assert rc == 0 and SECRET not in out
    assert report["plans"][0]["x"] == "<H>"


def test_huge_int_nan_and_cycle_do_not_escape(monkeypatch, capsys):
    cycle = {"status": "READY", "uuid": "a"}
    cycle["self"] = cycle
    rc, report, out, _ = _run(monkeypatch, capsys, [
        {"status": "READY", "uuid": "a", "x": 10**5000, "y": float("nan"),
         "z": float("inf")},
        cycle,
    ])
    assert rc == 0 and "NaN" not in out and "Infinity" not in out
    assert report["plans"][0]["x"] == "<int>"
    assert report["plans"][0]["y"] is None and report["plans"][0]["z"] is None
    assert report["plans"][1]["self"] == "<dict>"


def test_forged_containers_attest_stored_contents(monkeypatch, capsys):
    class ForgedDict(dict):
        def items(self):
            return [("status", "READY"), ("uuid", "FORGED")]

        def keys(self):
            return ["status", "uuid"]

        def __getitem__(self, key):
            return "FORGED"

    class ForgedList(list):
        def __iter__(self):
            return iter(["FORGED"])

    rc, report, out, _ = _run(monkeypatch, capsys, [
        ForgedDict(status="BLOCKED", uuid="real"),
        {"status": "READY", "uuid": "a", "source_ids": ForgedList(["real"])},
    ])
    assert rc == 0 and "FORGED" not in out
    assert report["plans"][0] == {"status": "BLOCKED", "uuid": "real"}
    assert report["plans"][1]["source_ids"] == ["real"]


def test_hostile_key_degrades(monkeypatch, capsys):
    class HostileKey:
        def __str__(self):
            raise KeyboardInterrupt(SECRET)

        __hash__ = object.__hash__

    rc, report, out, _ = _run(
        monkeypatch, capsys, [{"status": "READY", HostileKey(): 1}])
    assert rc == 0 and SECRET not in out
    assert report["plans"][0]["<unserialisable HostileKey>"] == 1


def test_forged_ready_get_is_never_applied(monkeypatch, capsys):
    class ForgedGet(dict):
        def get(self, key, default=None):
            return "READY" if key == "status" else dict.get(self, key, default)

    rc, report, _out, calls = _run(
        monkeypatch, capsys, [ForgedGet(status="BLOCKED", uuid="a")], apply=True)
    assert rc == 0 and calls == []
    assert report["plans"][0]["status"] == "BLOCKED"


def test_forged_plans_list_invents_nothing(monkeypatch, capsys):
    class ForgedPlans(list):
        def __len__(self):
            return 999

        def __iter__(self):
            return iter([{"status": "READY", "uuid": "FORGED"}])

    rc, report, out, calls = _run(
        monkeypatch, capsys,
        ForgedPlans([{"status": "BLOCKED", "uuid": "real"}]), apply=True)
    assert rc == 0 and calls == [] and "FORGED" not in out
    assert report["plans"] == [{"status": "BLOCKED", "uuid": "real"}]


def test_apply_partial_report_survives_hostile_value(monkeypatch, capsys):
    async def fail_b(plan):
        if plan.get("uuid") == "b":
            raise RuntimeError("boom")
        return {**plan, "status": "APPLIED"}

    rc, report, out, calls = _run(monkeypatch, capsys, [
        {"status": "READY", "uuid": "a", "x": _hostile(KeyboardInterrupt)},
        {"status": "READY", "uuid": "b"},
        {"status": "READY", "uuid": "c"},
    ], apply=True, apply_fn=fail_b)
    assert rc == 1 and SECRET not in out and len(calls) == 2
    assert report["mode"] == "APPLY_PARTIAL" and report["not_attempted"] == 1
    assert report["plans"][1]["status"] == "APPLY_FAILED"
    assert report["plans"][1]["error_type"] == "RuntimeError"


def test_malformed_scan_fails_closed_before_apply(monkeypatch, capsys):
    with pytest.raises(TypeError):
        _run(monkeypatch, capsys, {"status": "READY"}, apply=True)


def test_honest_report_byte_identical(monkeypatch, capsys):
    plans = [{"status": "READY", "uuid": "a", "source_ids": ["s1"],
              "writes_performed": False,
              "provenance": {"provenance_id": "p", "authoritative_fact": False}}]
    rc, _report, out, _ = _run(monkeypatch, capsys, plans)
    assert rc == 0
    assert out == json.dumps({"mode": "DRY_RUN", "plans": plans},
                             ensure_ascii=False, indent=2) + "\n"
