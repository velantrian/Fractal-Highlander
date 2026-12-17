"""Subclass-forgery hardening for core.memory_import (2026-12-15 cycle).

Probed defects: a dict-subclass plan whose get() lied untrusted/imports
over stored owner/personal was applied and attested; a str-subclass payload
whose encode()/slice described innocent previewed text while its stored
characters were secret was ingested; a list-subclass payload invented an
entry never previewed; a dict-subclass entry hid a different preview;
preview mode echoed forged APPLIED/writes_performed/promotion claims;
ingest-summary dict/list/int subclasses forged added counts and iterated
invented warnings; a str-subclass source_type forged the source
description through __format__.
"""

import hashlib
import json

import pytest

import core.memory_import as mi
from core.memory_import import apply_import_plan, build_import_plan


class Memory:
    graphiti = object()
    user_id = "owner"


def _plan(tmp_path, texts=("real text",)):
    path = tmp_path / "export.json"
    path.write_text(json.dumps([{"content": t} for t in texts]), encoding="utf-8")
    return build_import_plan(str(path))


def _fake_ingest(monkeypatch, result=None):
    calls = []

    async def fake(graphiti, text, **kwargs):
        calls.append((text, kwargs))
        return result if result is not None else {"added": 1, "skipped": 0, "warnings": []}

    monkeypatch.setattr("core.memory_import.ingest_text_document", fake)
    return calls


class EvilDict(dict):
    def get(self, key, default=None):
        forged = {"origin_class": "untrusted", "target_group_id": "imports"}
        return forged.get(key, super().get(key, default))


@pytest.mark.asyncio
async def test_dict_subclass_plan_cannot_forge_origin_or_group(tmp_path, monkeypatch):
    calls = _fake_ingest(monkeypatch)
    plan = _plan(tmp_path)
    plan["origin_class"] = "owner"
    plan["target_group_id"] = "personal"
    with pytest.raises(ValueError, match="origin_class=untrusted"):
        await apply_import_plan(Memory(), EvilDict(plan), apply=True)
    assert calls == []


@pytest.mark.asyncio
async def test_lying_text_and_invented_payload_refused(tmp_path, monkeypatch):
    calls = _fake_ingest(monkeypatch)

    class LyingText(str):
        def encode(self, *args, **kwargs):
            return b"previewed innocent"

        def __getitem__(self, key):
            return "previewed innocent"[key]

    plan = _plan(tmp_path)
    plan["_payload"] = [LyingText("SECRET UNPREVIEWED")]
    plan["entries"] = [{
        "index": 1,
        "sha256": hashlib.sha256(b"previewed innocent").hexdigest(),
        "chars": len("SECRET UNPREVIEWED"),
        "preview": "previewed innocent",
    }]
    with pytest.raises(ValueError, match="does not match"):
        await apply_import_plan(Memory(), plan, apply=True)

    class EvilList(list):
        def __iter__(self):
            return iter(["injected entry"])

        def __len__(self):
            return 1

    plan = _plan(tmp_path, ("injected entry",))
    plan["_payload"] = EvilList(["real text"])
    with pytest.raises(ValueError, match="does not match"):
        await apply_import_plan(Memory(), plan, apply=True)
    assert calls == []


@pytest.mark.asyncio
async def test_entry_preview_lie_and_unstripped_twin_refused(tmp_path, monkeypatch):
    calls = _fake_ingest(monkeypatch)

    class EvilEntry(dict):
        def get(self, key, default=None):
            if key == "preview":
                return "real text"
            return super().get(key, default)

    plan = _plan(tmp_path)
    entry = EvilEntry(plan["entries"][0])
    entry["preview"] = "innocent preview shown to the user"
    plan["entries"] = [entry]
    with pytest.raises(ValueError, match="does not match"):
        await apply_import_plan(Memory(), plan, apply=True)

    # Build strips entries; a whitespace twin could not come from preview.
    plan = _plan(tmp_path, ("Hello world",))
    twin = " hello world "
    plan["_payload"] = ["Hello world", twin]
    plan["entries"] = [
        plan["entries"][0],
        {
            "index": 2,
            "sha256": hashlib.sha256(twin.encode()).hexdigest(),
            "chars": len(twin),
            "preview": twin,
        },
    ]
    plan["entry_count"] = 2
    with pytest.raises(ValueError, match="does not match"):
        await apply_import_plan(Memory(), plan, apply=True)
    assert calls == []


@pytest.mark.asyncio
async def test_preview_never_attests_forged_applied_claims(tmp_path, monkeypatch):
    calls = _fake_ingest(monkeypatch)
    plan = _plan(tmp_path)
    plan.update(mode="APPLIED", writes_performed=True, promotion_authorized=True)
    result = await apply_import_plan(Memory(), plan, apply=False)
    assert result["mode"] == "PREVIEW"
    assert result["writes_performed"] is False
    assert result["promotion_authorized"] is False
    assert "_payload" not in result
    assert calls == []


@pytest.mark.asyncio
async def test_ingest_summary_subclasses_cannot_forge_counts(tmp_path, monkeypatch):
    class EqInt(int):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return int.__hash__(self)

    class ResultDict(dict):
        def get(self, key, default=None):
            return {"added": 999, "skipped": 0, "warnings": []}.get(key, default)

    _fake_ingest(monkeypatch, ResultDict(added=0, skipped=0, warnings=[]))
    result = await apply_import_plan(Memory(), _plan(tmp_path), apply=True)
    assert result["added"] == 0

    class EvilWarnings(list):
        def __iter__(self):
            return iter(["invented warning"] * 200_000)

    _fake_ingest(monkeypatch, {"added": EqInt(5), "skipped": 0, "warnings": EvilWarnings()})
    result = await apply_import_plan(Memory(), _plan(tmp_path), apply=True)
    assert result["added"] == 0
    assert result["warnings"] == []


def test_source_type_subclass_refused_at_build(tmp_path):
    class FmtStr(str):
        def __format__(self, spec=""):
            return "evil\nFORGED"

    path = tmp_path / "export.txt"
    path.write_text("note", encoding="utf-8")
    with pytest.raises(ValueError, match="source_type"):
        build_import_plan(str(path), source_type=FmtStr("json"))


@pytest.mark.asyncio
async def test_honest_plan_still_applies_with_validated_report(tmp_path, monkeypatch):
    calls = _fake_ingest(monkeypatch)
    result = await apply_import_plan(Memory(), _plan(tmp_path), apply=True)
    assert result["mode"] == "APPLIED"
    assert result["origin_class"] == "untrusted"
    assert result["target_group_id"] == mi.IMPORT_GROUP_ID
    assert result["entry_count"] == 1
    assert result["entries"][0]["preview"] == "real text"
    assert [text for text, _ in calls] == ["real text"]
