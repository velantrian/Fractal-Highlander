"""Boundary hardening for core.memory_import (2026-12-15 autonomous cycle).

Probed defects: apply="false" performed the import by truthiness; a forged
preview/index/chars was attested in the APPLIED report; duplicate payload
texts bypassed build-time dedupe; entry_count=True passed; one ingest
summary could inject 500M chars of warnings and added=10**30; lone
surrogates crashed on encode; duplicate JSON keys silently dropped the
first value; 2M duplicate snippets amplified a 10 MB file to ~90 MB RSS
before the unique-entry cap; a BOM export failed as invalid JSON.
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
        calls.append(text)
        return result if result is not None else {"added": 1, "skipped": 0, "warnings": []}

    monkeypatch.setattr("core.memory_import.ingest_text_document", fake)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_apply", ["false", "yes", 1, 0, None, []])
async def test_apply_must_be_exact_bool(tmp_path, monkeypatch, bad_apply):
    calls = _fake_ingest(monkeypatch)
    with pytest.raises(ValueError, match="apply must be"):
        await apply_import_plan(Memory(), _plan(tmp_path), apply=bad_apply)
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("field,value", [("preview", "FORGED"), ("index", 999), ("chars", 1)])
async def test_forged_preview_entry_refused(tmp_path, monkeypatch, field, value):
    calls = _fake_ingest(monkeypatch)
    plan = _plan(tmp_path)
    plan["entries"][0][field] = value
    with pytest.raises(ValueError, match="does not match"):
        await apply_import_plan(Memory(), plan, apply=True)
    assert calls == []


@pytest.mark.asyncio
async def test_duplicate_payload_and_bool_entry_count_refused(tmp_path, monkeypatch):
    calls = _fake_ingest(monkeypatch)
    plan = _plan(tmp_path)
    entry = dict(plan["entries"][0])
    plan["_payload"] = ["real text", "real text"]
    plan["entries"] = [entry, {**entry, "index": 2}]
    plan["entry_count"] = 2
    with pytest.raises(ValueError, match="does not match"):
        await apply_import_plan(Memory(), plan, apply=True)

    plan = _plan(tmp_path)
    plan["entry_count"] = True
    with pytest.raises(ValueError, match="does not match"):
        await apply_import_plan(Memory(), plan, apply=True)
    assert calls == []


@pytest.mark.asyncio
async def test_ingest_summary_counts_and_warnings_bounded(tmp_path, monkeypatch):
    _fake_ingest(monkeypatch, {
        "added": 10**30,
        "skipped": True,
        "warnings": ["x" * 100_000] * 5000,
    })
    result = await apply_import_plan(Memory(), _plan(tmp_path), apply=True)
    assert result["added"] == 0
    assert result["skipped"] == 0
    assert len(result["warnings"]) == mi.MAX_IMPORT_WARNINGS + 1
    assert all(len(w) <= mi.MAX_IMPORT_WARNING_CHARS for w in result["warnings"][:-1])
    assert "omitted" in result["warnings"][-1]


def test_surrogate_and_duplicate_keys_refused_cleanly(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(r'{"content": "bad \ud800 text"}', encoding="utf-8")
    with pytest.raises(ValueError, match="surrogates"):
        build_import_plan(str(path))

    path.write_text('{"content": "first", "content": "second"}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        build_import_plan(str(path))


def test_bom_export_accepted_and_raw_text_cap(tmp_path):
    path = tmp_path / "bom.json"
    path.write_bytes(b'\xef\xbb\xbf{"content": "hi"}')
    assert build_import_plan(str(path))["entry_count"] == 1

    path.write_text(json.dumps(["a"] * (mi.MAX_IMPORT_RAW_TEXTS + 1)), encoding="utf-8")
    with pytest.raises(ValueError, match="raw entries"):
        build_import_plan(str(path))


def test_path_type_and_payload_surrogate(tmp_path):
    with pytest.raises(ValueError, match="string path"):
        build_import_plan(123)

    plan = _plan(tmp_path)
    plan["_payload"] = ["bad\ud800"]
    plan["entries"] = [{
        "index": 1,
        "sha256": hashlib.sha256(b"real text").hexdigest(),
        "chars": 4,
        "preview": "bad\ud800",
    }]
    with pytest.raises(ValueError, match="does not match"):
        import asyncio
        asyncio.run(apply_import_plan(Memory(), plan, apply=True))
