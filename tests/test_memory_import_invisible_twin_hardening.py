"""Invisible/blank twins in external memory import.

Imported text crossed the trust boundary raw: "fact" beside
"fact<U+2800>" previewed as two entries, invisible-only and
combining-only strings attested as real memory, an invisible
"content" field hid the real text in sibling fields, a forged plan
echoed verified=True and a bidi-spoofed source_path, and ingest
warnings carried bidi overrides into the APPLIED report.
"""

import hashlib
import json

import pytest

from core import memory_import as mi
from core.memory_import import apply_import_plan, build_import_plan

INVISIBLE = [
    "\u2800", "\ue000", "\ufffe", "\u034f", "\u3164", "\u115f",
    "\ufffc", "\u17b4", "\u00ad", "\ufe0f", "\U000e0100",
]


def _write(tmp_path, name, payload):
    path = tmp_path / name
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("glyph", INVISIBLE)
def test_invisible_twin_folds_into_honest_entry(tmp_path, glyph):
    plan = build_import_plan(
        _write(tmp_path, "a.json", ["fact", "fact" + glyph, glyph + "fact"])
    )
    assert plan["entry_count"] == 1
    assert plan["entries"][0]["preview"] == "fact"
    assert plan["_payload"] == ["fact"]


@pytest.mark.parametrize("glyph", INVISIBLE + ["\u0301", "\u200d", "\u200c"])
def test_invisible_only_entry_not_attested(tmp_path, glyph):
    plan = build_import_plan(_write(tmp_path, "a.json", [glyph, "real"]))
    assert plan["entry_count"] == 1
    assert plan["_payload"] == ["real"]


def test_nfd_and_nbsp_twins_fold(tmp_path):
    plan = build_import_plan(
        _write(tmp_path, "a.json", ["caf\u00e9", "cafe\u0301", "a b", "a\u00a0b"])
    )
    assert plan["_payload"] == ["caf\u00e9", "a b"]


def test_invisible_content_does_not_hide_sibling_text(tmp_path):
    plan = build_import_plan(
        _write(tmp_path, "a.json", {"content": "\u2800\ue000", "note": "real memory"})
    )
    assert plan["_payload"] == ["real memory"]


def test_numeric_content_does_not_hide_sibling_text(tmp_path):
    plan = build_import_plan(
        _write(tmp_path, "a.json", {"content": 123, "note": "real memory"})
    )
    assert plan["_payload"] == ["real memory"]


def test_preferred_content_still_wins_over_siblings(tmp_path):
    plan = build_import_plan(
        _write(tmp_path, "a.json", {"content": "chosen", "note": "ignored"})
    )
    assert plan["_payload"] == ["chosen"]


def test_plain_text_invisible_only_imports_nothing(tmp_path):
    plan = build_import_plan(_write(tmp_path, "a.txt", "\u2800\ue000\u0301"))
    assert plan["entry_count"] == 0


def test_emoji_and_cyrillic_survive_cleaning(tmp_path):
    plan = build_import_plan(
        _write(tmp_path, "a.json", ["\u0412\u0435\u043b\u0430\u043d \U0001f525", "family \U0001f468\u200d\U0001f469\u200d\U0001f467"])
    )
    assert plan["entry_count"] == 2
    assert "\u0412\u0435\u043b\u0430\u043d" in plan["_payload"][0]
    assert "\u200d" in plan["_payload"][1]


def _forged_plan(payload, **extra):
    plan = {
        "origin_class": "untrusted",
        "target_group_id": mi.IMPORT_GROUP_ID,
        "entry_count": len(payload),
        "entries": [
            {
                "index": i,
                "sha256": hashlib.sha256(t.encode("utf-8")).hexdigest(),
                "chars": len(t),
                "preview": t[:240],
            }
            for i, t in enumerate(payload, start=1)
        ],
        "_payload": payload,
        "source_type": "json",
        "source_sha256": "0" * 64,
    }
    plan.update(extra)
    return plan


class _Memory:
    graphiti = object()
    user_id = "owner"


@pytest.mark.parametrize(
    "payload",
    [["\u2800\ue000"], ["fact\u2800"], ["cafe\u0301"], ["a\u00a0b"], ["\u0301"]],
)
@pytest.mark.asyncio
async def test_noncanonical_payload_refused_at_apply(monkeypatch, payload):
    calls = []

    async def fake_ingest(graphiti, text, **kwargs):
        calls.append(text)
        return {"added": 1, "skipped": 0, "warnings": []}

    monkeypatch.setattr("core.memory_import.ingest_text_document", fake_ingest)
    with pytest.raises(ValueError, match="previewed"):
        await apply_import_plan(_Memory(), _forged_plan(payload), apply=True)
    assert calls == []


@pytest.mark.asyncio
async def test_forged_claims_and_bidi_path_not_echoed(monkeypatch):
    async def fake_ingest(graphiti, text, **kwargs):
        return {
            "added": 1,
            "skipped": 0,
            "warnings": ["warn\u202e spoof \u2800\ue000 end"],
        }

    monkeypatch.setattr("core.memory_import.ingest_text_document", fake_ingest)
    plan = _forged_plan(
        ["real text"],
        verified=True,
        promotion_authorized=True,
        source_path="/etc/passwd\u202egnp.txt",
    )
    preview = await apply_import_plan(_Memory(), plan, apply=False)
    assert "verified" not in preview
    assert "\u202e" not in preview["source_path"]
    result = await apply_import_plan(_Memory(), plan, apply=True)
    assert result["mode"] == "APPLIED"
    assert "verified" not in result
    assert "\u202e" not in result["source_path"]
    assert result["warnings"] == ["warn spoof  end"]
