"""CI-CM hardening: import preview honesty, persist status, recall budget, erasure alias."""
import asyncio
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from core import persist_outcomes
from core.erasure_guard import blocked_node, token_hashes, visible_edge
from core.memory_import import apply_import_plan, build_import_plan

ROOT = Path(__file__).resolve().parents[1]


def test_memory_import_importable_first_in_fresh_interpreter():
    # Regression: core.memory_import -> knowledge -> core.memory_import cycle
    # crashed unless something else imported knowledge first.
    proc = subprocess.run(
        [sys.executable, "-c", "from core.memory_import import build_import_plan; print('ok')"],
        cwd=ROOT, env={"PYTHONPATH": "src:.", "PATH": "/usr/bin:/bin"},
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "ok" in proc.stdout


def _plan(tmp_path):
    path = tmp_path / "export.json"
    path.write_text(json.dumps([{"content": "hello"}, {"identity": ["a"], "content": "second"}]))
    return build_import_plan(str(path))


def test_apply_refuses_payload_changed_after_preview(tmp_path, monkeypatch):
    plan = _plan(tmp_path)
    plan["_payload"].append("INJECTED never previewed")
    with pytest.raises(ValueError, match="previewed"):
        asyncio.run(apply_import_plan(object(), plan, apply=True))
    plan = _plan(tmp_path)
    plan["_payload"][0] = "REPLACED"
    with pytest.raises(ValueError, match="previewed"):
        asyncio.run(apply_import_plan(object(), plan, apply=True))
    plan = _plan(tmp_path)
    plan["_payload"] = "abc"  # string payload must not ingest per character
    with pytest.raises(ValueError, match="previewed"):
        asyncio.run(apply_import_plan(object(), plan, apply=True))


def test_apply_counts_and_warnings_are_type_checked(tmp_path, monkeypatch):
    import knowledge.ingest as ingest

    async def fake(graphiti, text, **kwargs):
        return {"added": True, "skipped": "3", "warnings": "oops-string"}

    monkeypatch.setattr(ingest, "ingest_text_document", fake)

    class Memory:
        graphiti = None
        user_id = "u1"

    out = asyncio.run(apply_import_plan(Memory(), _plan(tmp_path), apply=True))
    assert out["added"] == 0 and out["skipped"] == 0 and out["warnings"] == []
    assert out["mode"] == "PARTIAL" and out["writes_performed"] is False and out["promotion_authorized"] is False


def test_import_rejects_deep_nesting_nan_and_forged_source_type(tmp_path):
    deep = tmp_path / "deep.json"
    deep.write_text("[" * 3000 + "]" * 3000)
    with pytest.raises(ValueError, match="nested|invalid"):
        build_import_plan(str(deep))
    nan = tmp_path / "nan.json"
    nan.write_text('[{"content": "a", "score": NaN}]')
    with pytest.raises(ValueError):
        build_import_plan(str(nan))
    ok = tmp_path / "ok.json"
    ok.write_text('[{"content": "a"}]')
    with pytest.raises(ValueError, match="source_type"):
        build_import_plan(str(ok), source_type="x\nFORGED LOG")


@pytest.fixture(autouse=True)
def _clean_outcomes():
    persist_outcomes.clear()
    yield
    persist_outcomes.clear()


def test_persist_status_vocabulary_and_terminal_honesty():
    assert persist_outcomes.record("chat:1", {"status": 42}, user_id="alice") is False
    assert persist_outcomes.get("chat:1") is None
    persist_outcomes.mark_pending("chat:1", user_id="alice")
    assert persist_outcomes.record("chat:1", {"status": "persisted"}, user_id="alice")
    # Terminal verdict is not downgraded or contradicted by a repeat.
    assert persist_outcomes.record("chat:1", {"status": "pending"}, user_id="alice") is False
    assert persist_outcomes.record("chat:1", {"status": "failed"}, user_id="alice") is False
    assert persist_outcomes.get("chat:1", user_id="alice")["status"] == "persisted"


def test_persist_ownership_not_transferable_and_alias_isolated():
    # Arbitrary nested payloads are refused, not stored/echoed (2026-12-15 bounds pass).
    assert persist_outcomes.record("chat:2", {"status": "persisted", "nested": {"x": 1}}, user_id="alice") is False
    assert persist_outcomes.record("chat:2", {"status": "persisted", "episode_uuid": "ep-2"}, user_id="alice") is True
    assert persist_outcomes.record("chat:2", {"status": "persisted", "episode_uuid": "ep-2"}, user_id="mallory") is False
    assert persist_outcomes.get("chat:2", user_id="mallory") is None
    entry = persist_outcomes.get("chat:2", user_id="alice")
    entry["episode_uuid"] = "forged"
    assert persist_outcomes.get("chat:2", user_id="alice")["episode_uuid"] == "ep-2"
    # Ownerless entries are internal-only, not visible to any named user.
    persist_outcomes.record("chat:3", {"status": "persisted"})
    assert persist_outcomes.get("chat:3", user_id="mallory") is None
    assert persist_outcomes.get("chat:3")["status"] == "persisted"
    with pytest.raises(ValueError):
        persist_outcomes.new_persist_id("a\nFORGED")
    assert persist_outcomes.record(123, {"status": "persisted"}) is False
    assert persist_outcomes.record("chat:4", "persisted") is False


def test_recall_budget_rejects_nan_inf_bool_and_bad_limit():
    from core.memory_ops import _validate_budget

    for bad in (math.nan, math.inf, True, "5", 0, -1):
        with pytest.raises(ValueError, match="timeout_seconds"):
            _validate_budget("limit", 10, bad)
    for bad_limit in (True, 2.5, "10", 0, -3):
        with pytest.raises(ValueError, match="limit"):
            _validate_budget("limit", bad_limit, 1.0)
    _validate_budget("limit", 10, None)
    _validate_budget("max_tokens", 4000, 2.5)


def test_erasure_alias_injection_fails_closed():
    assert "e.deleted" in blocked_node("e")
    for bad in ("e) OR true //", "e.deleted", "1e", "", None, "e\n"):
        with pytest.raises(ValueError, match="alias"):
            blocked_node(bad)
    with pytest.raises(ValueError, match="alias"):
        visible_edge("r", "a", "b) OR true //")
    with pytest.raises(ValueError, match="cap"):
        token_hashes("distinctive-token", cap=-1)
    assert token_hashes(None) == [] and token_hashes(123) == []
