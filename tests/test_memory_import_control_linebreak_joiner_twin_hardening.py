"""Control / line-break / isolated-joiner twins in memory import.

_clean_import_text kept every Cc control (NUL, BEL, ESC, DEL, NEL),
the Zl/Zp line/paragraph separators and edge/isolated ZWJ/ZWNJ, so
"fact" beside "fact<U+200D>", "a b" spelled with U+2028 instead of a
break, and "a<NUL>b" previewed as distinct memory that dedupe could
not fold; ingest warnings/source_path echoed raw newlines, forging
extra report lines. Honest multiline text, emoji ZWJ sequences and
Persian ZWNJ must survive.
"""

import hashlib
import json

import pytest

from core import memory_import as mi
from core.memory_import import apply_import_plan, build_import_plan


def _write(tmp_path, payload):
    path = tmp_path / "a.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize(
    "twin",
    [
        "fact\u200d", "fact\u200c", "\u200dfact", "\u200cfact",
        "fa\u200dct", "fa\u200cct", "fact \u200d", "fact\u200d ",
    ],
)
def test_isolated_joiner_twin_folds(tmp_path, twin):
    plan = build_import_plan(_write(tmp_path, ["fact", twin]))
    assert plan["_payload"] == ["fact"]


@pytest.mark.parametrize(
    "glyph", ["\x00", "\x07", "\x08", "\x1b", "\x7f", "\x80", "\x9f", "\x1c"]
)
def test_control_glyph_twin_folds(tmp_path, glyph):
    plan = build_import_plan(_write(tmp_path, ["fact", "fa" + glyph + "ct"]))
    assert plan["_payload"] == ["fact"]


@pytest.mark.parametrize(
    "break_glyph", ["\r", "\r\n", "\x85", "\u2028", "\u2029", "\x0b", "\x0c"]
)
def test_linebreak_spellings_fold_to_one_entry(tmp_path, break_glyph):
    plan = build_import_plan(
        _write(tmp_path, ["line one\nline two", "line one" + break_glyph + "line two"])
    )
    assert plan["_payload"] == ["line one\nline two"]


def test_honest_multiline_tab_and_joiners_survive(tmp_path):
    family = "family \U0001f468\u200d\U0001f469\u200d\U0001f467"
    persian = "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"
    plan = build_import_plan(
        _write(tmp_path, ["a\tb\nc d", family, persian])
    )
    assert plan["_payload"] == ["a\tb\nc d", family, persian]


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
    "payload", [["fact\u200d"], ["a\x00b"], ["a\u2028b"], ["a\rb"]]
)
@pytest.mark.asyncio
async def test_noncanonical_control_payload_refused_at_apply(monkeypatch, payload):
    calls = []

    async def fake_ingest(graphiti, text, **kwargs):
        calls.append(text)
        return {"added": 1, "skipped": 0, "warnings": []}

    monkeypatch.setattr("core.memory_import.ingest_text_document", fake_ingest)
    with pytest.raises(ValueError, match="previewed"):
        await apply_import_plan(_Memory(), _forged_plan(payload), apply=True)
    assert calls == []


@pytest.mark.asyncio
async def test_report_text_cannot_forge_lines(monkeypatch):
    async def fake_ingest(graphiti, text, **kwargs):
        return {
            "added": 1,
            "skipped": 0,
            "warnings": ["warn\nFORGED applied\r\nnext\x00\x7f\u2028line"],
        }

    monkeypatch.setattr("core.memory_import.ingest_text_document", fake_ingest)
    plan = _forged_plan(["real text"], source_path="/tmp/a\nFORGED.txt")
    preview = await apply_import_plan(_Memory(), plan, apply=False)
    assert "\n" not in preview["source_path"]
    result = await apply_import_plan(_Memory(), plan, apply=True)
    assert result["warnings"] == ["warn FORGED applied  next   line"]
    assert "\n" not in result["source_path"]
