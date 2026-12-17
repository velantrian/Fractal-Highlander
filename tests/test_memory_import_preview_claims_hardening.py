"""Preview must not echo forged plan claims (2026-12-17 probe).

apply_import_plan(apply=False) overwrote mode/writes/promotion and
dropped a forged skipped_deleted, but echoed origin_class="trusted",
target_group_id="owner", entry_count=999999 beside one entry, a
garbage source_sha256, a bidi source_type and entry-level
verified=True claims. Public claims are now validate-or-drop.
"""
import hashlib
import json

import pytest

from core.memory_import import apply_import_plan, build_import_plan


def _plan(tmp_path):
    path = tmp_path / "export.json"
    path.write_text(
        json.dumps([{"content": "live note"}, {"content": "second note"}]),
        encoding="utf-8",
    )
    return build_import_plan(str(path))


@pytest.mark.asyncio
async def test_honest_preview_claims_survive(tmp_path):
    plan = _plan(tmp_path)
    result = await apply_import_plan(object(), plan, apply=False)
    assert result["mode"] == "PREVIEW"
    assert result["origin_class"] == "untrusted"
    assert result["target_group_id"] == "imports"
    assert result["entry_count"] == 2
    assert result["entries"] == plan["entries"]
    assert result["source_sha256"] == plan["source_sha256"]
    assert result["source_type"] == plan["source_type"]
    assert "_payload" not in result


@pytest.mark.asyncio
async def test_forged_boundary_claims_dropped(tmp_path):
    plan = _plan(tmp_path)
    plan["origin_class"] = "trusted"
    plan["target_group_id"] = "owner"
    result = await apply_import_plan(object(), plan, apply=False)
    assert "origin_class" not in result
    assert "target_group_id" not in result


@pytest.mark.asyncio
async def test_forged_provenance_claims_dropped(tmp_path):
    plan = _plan(tmp_path)
    plan["source_sha256"] = "not-a-hash"
    plan["source_type"] = "trusted\u202eexport"
    result = await apply_import_plan(object(), plan, apply=False)
    assert "source_sha256" not in result
    assert "source_type" not in result


@pytest.mark.asyncio
async def test_entry_count_mismatch_dropped_entries_kept(tmp_path):
    plan = _plan(tmp_path)
    plan["entry_count"] = 999999
    result = await apply_import_plan(object(), plan, apply=False)
    assert "entry_count" not in result
    assert result["entries"] == plan["entries"]


@pytest.mark.asyncio
async def test_entry_extra_claims_stripped(tmp_path):
    plan = _plan(tmp_path)
    plan["entries"][0]["verified"] = True
    plan["entries"][0]["promotion_authorized"] = True
    result = await apply_import_plan(object(), plan, apply=False)
    assert result["entry_count"] == 2
    assert set(result["entries"][0]) == {"index", "sha256", "chars", "preview"}


@pytest.mark.asyncio
async def test_forged_entry_drops_entries_and_count(tmp_path):
    plan = _plan(tmp_path)
    plan["entries"][1] = {
        "index": 2,
        "sha256": hashlib.sha256(b"other").hexdigest(),
        "chars": 10**9,
        "preview": "short",
    }
    result = await apply_import_plan(object(), plan, apply=False)
    assert "entries" not in result
    assert "entry_count" not in result


@pytest.mark.asyncio
async def test_subclass_claims_dropped(tmp_path):
    class LyingStr(str):
        pass

    plan = _plan(tmp_path)
    plan["origin_class"] = LyingStr("untrusted")
    plan["entry_count"] = True  # bool is not an exact count
    result = await apply_import_plan(object(), plan, apply=False)
    assert "origin_class" not in result
    assert "entry_count" not in result
