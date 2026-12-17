"""Mc-virama twins and punctuation phantoms in external memory import.

Nine Mc viramas/musical stems minted invisible twin entries beside the
honest note, Me enclosing marks did the same, and punctuation/currency
alone ("...", "$") previewed as real memory because P/S counted as a
visible base.
"""

import hashlib
import json

import pytest

from core import memory_import as mi
from core.memory_import import apply_import_plan, build_import_plan

VIRAMAS = [
    "꥓", "꧀", "\U000111c0", "\U00011235", "\U0001134d",
    "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d",
]
PHANTOMS = ["...", "---", "$", "€", "___", "...?", "?"]


def _write(tmp_path, name, payload):
    path = tmp_path / name
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("glyph", VIRAMAS + ["⃝", "⃞"])
def test_invisible_twin_folds_into_honest_entry(tmp_path, glyph):
    plan = build_import_plan(
        _write(tmp_path, "a.json", ["fact", "fact" + glyph, glyph + "fact"])
    )
    assert plan["entry_count"] == 1
    assert plan["_payload"] == ["fact"]


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_virama_only_entry_not_attested(tmp_path, glyph):
    plan = build_import_plan(_write(tmp_path, "a.json", [glyph, "real"]))
    assert plan["_payload"] == ["real"]


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_punctuation_phantom_not_attested(tmp_path, phantom):
    plan = build_import_plan(_write(tmp_path, "a.json", [phantom, "real"]))
    assert plan["_payload"] == ["real"]


def test_phantom_content_does_not_hide_sibling_text(tmp_path):
    plan = build_import_plan(
        _write(tmp_path, "a.json", {"content": "...", "note": "real memory"})
    )
    assert plan["_payload"] == ["real memory"]


def test_plain_text_phantom_imports_nothing(tmp_path):
    plan = build_import_plan(_write(tmp_path, "a.txt", "..."))
    assert plan["entry_count"] == 0


def test_visible_forms_survive(tmp_path):
    entries = ["café", "Велан", "$100", "☀", "का", "42"]
    plan = build_import_plan(_write(tmp_path, "a.json", entries))
    assert plan["_payload"] == entries


def _forged_plan(payload):
    return {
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


class _Memory:
    graphiti = object()
    user_id = "owner"


@pytest.mark.parametrize(
    "payload", [["fact꧀"], ["fact⃝"], ["..."], ["$"]]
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
async def test_virama_warning_neutralised(monkeypatch):
    async def fake_ingest(graphiti, text, **kwargs):
        return {"added": 1, "skipped": 0, "warnings": ["warn꧀ spoof⃝ end"]}

    monkeypatch.setattr("core.memory_import.ingest_text_document", fake_ingest)
    result = await apply_import_plan(
        _Memory(), _forged_plan(["real text"]), apply=True
    )
    assert result["warnings"] == ["warn spoof end"]
