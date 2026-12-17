"""Tombstone resurrection in core.memory_import (2026-12-16 probe).

An export record marked deleted in the source (deleted / deleted_at /
tombstone / status="deleted", any spelling) was imported as live
memory: the deletion provenance was dropped and erased material
resurrected in the imports namespace with no trace in preview.
Now a tombstoned record's whole subtree is skipped, live siblings
still import, and the skip is counted as skipped_deleted in the
plan and attested in the apply report.
"""
import json

import pytest

import core.memory_import as mi
from core.memory_import import apply_import_plan, build_import_plan


class Memory:
    graphiti = object()
    user_id = "owner"


def _plan(tmp_path, obj, suffix=".json"):
    path = tmp_path / f"export{suffix}"
    path.write_text(
        obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False),
        encoding="utf-8",
    )
    return build_import_plan(str(path))


DEAD_RECORDS = [
    {"content": "erased secret", "deleted": True},
    {"content": "erased secret", "deleted_at": "2026-01-01T00:00:00Z"},
    {"content": "erased secret", "tombstone": True},
    {"content": "erased secret", "is_deleted": 1},
    {"content": "erased secret", "erased": True},
    {"content": "erased secret", "removed_at": 1767225600},
    {"content": "erased secret", "status": "deleted"},
    {"content": "erased secret", "status": "erased"},
    {"content": "erased secret", "state": "soft_deleted"},
    # Spelling twins name the same marker.
    {"content": "erased secret", "DELETED": True},
    {"content": "erased secret", "isDeleted": True},
    {"content": "erased secret", "deleted-at": "2026-01-01"},
    {"content": "erased secret", "deleted|at": "2026-01-01"},
    {"content": "erased secret", "dеleted": True},          # Cyrillic e
    {"content": "erased secret", "ｄｅｌｅｔｅｄ": True},  # fullwidth
    {"content": "erased secret", "deleted\u200b": True},    # ZWSP padding
    {"content": "erased secret", "deleted": "true"},
    {"content": "erased secret", "status": "DELETED"},
    {"content": "erased secret", "status": "dеleted"},      # Cyrillic e
    {"content": "erased secret", "deleted": {"at": "2026-01-01"}},
]

LIVE_RECORDS = [
    {"content": "live note"},
    {"content": "live note", "deleted": False},
    {"content": "live note", "deleted_at": None},
    {"content": "live note", "deleted": "false"},
    {"content": "live note", "is_deleted": 0},
    {"content": "live note", "status": "active"},
    {"content": "live note", "archived": True},
]


@pytest.mark.parametrize("record", DEAD_RECORDS)
def test_tombstoned_record_never_imports(tmp_path, record):
    plan = _plan(tmp_path, [record])
    assert plan["_payload"] == []
    assert plan["entry_count"] == 0
    assert plan["skipped_deleted"] == 1


@pytest.mark.parametrize("record", LIVE_RECORDS)
def test_live_record_still_imports(tmp_path, record):
    plan = _plan(tmp_path, [record])
    assert plan["_payload"] == ["live note"]
    assert plan["skipped_deleted"] == 0


def test_live_siblings_survive_and_skips_count(tmp_path):
    plan = _plan(tmp_path, [
        {"content": "first live"},
        {"content": "erased secret", "deleted": True},
        {"records": [{"content": "nested erased", "tombstone": True},
                     {"content": "nested live"}]},
        {"content": [{"text": "listed erased", "status": "deleted"},
                     {"text": "listed live"}]},
        {"content": "second live"},
    ])
    assert plan["_payload"] == [
        "first live", "nested live", "listed live", "second live"]
    assert plan["skipped_deleted"] == 3


def test_deleted_container_skips_whole_subtree(tmp_path):
    plan = _plan(tmp_path, {
        "deleted": True,
        "records": [{"content": "erased secret"},
                    {"content": "also erased"}],
    })
    assert plan["_payload"] == []
    assert plan["skipped_deleted"] == 1


def test_jsonl_tombstone_skipped(tmp_path):
    plan = _plan(
        tmp_path,
        '{"content": "erased secret", "deleted": true}\n'
        '{"content": "live note"}\n',
        suffix=".jsonl",
    )
    assert plan["_payload"] == ["live note"]
    assert plan["skipped_deleted"] == 1


def test_many_tombstones_counted_live_kept(tmp_path):
    records = [{"content": f"erased {i}", "deleted": True}
               for i in range(5000)]
    records.append({"content": "the live one"})
    plan = _plan(tmp_path, records)
    assert plan["_payload"] == ["the live one"]
    assert plan["skipped_deleted"] == 5000


@pytest.mark.asyncio
async def test_apply_attests_skipped_deleted(tmp_path, monkeypatch):
    calls = []

    async def fake(graphiti, text, **kwargs):
        calls.append(text)
        return {"added": 1, "skipped": 0, "warnings": [],
                "origin_class": "untrusted"}

    monkeypatch.setattr(mi, "ingest_text_document", fake)
    plan = _plan(tmp_path, [
        {"content": "live note"},
        {"content": "erased secret", "deleted": True},
    ])
    result = await apply_import_plan(Memory(), plan, apply=True)
    assert result["mode"] == "APPLIED"
    assert result["skipped_deleted"] == 1
    assert calls == ["live note"]


@pytest.mark.asyncio
async def test_all_deleted_apply_is_empty_with_count(tmp_path, monkeypatch):
    async def fake(graphiti, text, **kwargs):
        raise AssertionError("nothing live to ingest")

    monkeypatch.setattr(mi, "ingest_text_document", fake)
    plan = _plan(tmp_path, [{"content": "erased secret", "deleted": True}])
    result = await apply_import_plan(Memory(), plan, apply=True)
    assert result["mode"] == "EMPTY"
    assert result["skipped_deleted"] == 1
    assert result["writes_performed"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("forged", [True, -1, 10**30, "1", {"n": 1}])
async def test_forged_skipped_deleted_refused(tmp_path, monkeypatch, forged):
    calls = []

    async def fake(graphiti, text, **kwargs):
        calls.append(text)
        return {"added": 1, "skipped": 0, "warnings": []}

    monkeypatch.setattr(mi, "ingest_text_document", fake)
    plan = _plan(tmp_path, [{"content": "live note"}])
    plan["skipped_deleted"] = forged
    with pytest.raises(ValueError, match="provenance"):
        await apply_import_plan(Memory(), plan, apply=True)
    assert calls == []


@pytest.mark.asyncio
async def test_preview_drops_forged_skipped_deleted_claim(tmp_path):
    plan = _plan(tmp_path, [{"content": "live note"}])
    plan["skipped_deleted"] = {"verified": True}
    result = await apply_import_plan(Memory(), plan, apply=False)
    assert result["mode"] == "PREVIEW"
    assert "skipped_deleted" not in result
