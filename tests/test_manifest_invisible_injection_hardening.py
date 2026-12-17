"""json_to_markdown_manifest invisible/injection/truncation hardening.

Probes (2026-12-15): _inert knew only Cc/Cf, so braille-blank/private-use/
noncharacter/object-replacement/VS/Me glyphs minted twin module paths and
invisible-only fields attested phantom entries; descriptions rendered
stored markdown links, tracking images and raw HTML; structure/item/field
truncation was silent while success attested a complete manifest;
output == input (hardlink included) destroyed the source JSON; duplicate
JSON keys silently let a forged later value win.
"""
import importlib.util
import json
import os
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
_spec = importlib.util.spec_from_file_location(
    "j2m_invisible", SCRIPTS / "json_to_markdown_manifest.py")
j2m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(j2m)

BLANK = "\u2800"
INVISIBLE = [BLANK, "\u115f", "\ufffc", "\ue000", "\ufdd0", "\ufe0f",
             "\u0488", "\U000e0041", "\u034f", "\u17b4"]


def _run(tmp_path, payload):
    src = tmp_path / "in.json"
    src.write_text(payload if isinstance(payload, str)
                   else json.dumps(payload), encoding="utf-8")
    out = tmp_path / "out.md"
    j2m.convert_json_to_markdown(src, out)
    return src, out, out.read_text(encoding="utf-8")


@pytest.mark.parametrize("glyph", INVISIBLE)
def test_invisible_glyph_stripped_from_path(tmp_path, glyph):
    _, _, text = _run(tmp_path, {"project_name": "P", "structure": [
        {"path": f"core/memory{glyph}.py"}]})
    assert "core/memory.py" in text
    assert glyph not in text


@pytest.mark.parametrize("glyph", INVISIBLE)
def test_invisible_only_path_refused_before_writing(tmp_path, glyph):
    src = tmp_path / "in.json"
    src.write_text(json.dumps({"structure": [{"path": glyph * 2}]}),
                   encoding="utf-8")
    out = tmp_path / "out.md"
    out.write_text("previous", encoding="utf-8")
    with pytest.raises(ValueError):
        j2m.convert_json_to_markdown(src, out)
    assert out.read_text(encoding="utf-8") == "previous"


def test_invisible_only_name_and_description_not_attested(tmp_path):
    _, _, text = _run(tmp_path, {
        "project_name": BLANK * 2, "version": "\ue000",
        "structure": [{"path": "a.py", "description": "\ufffc",
                       "classes": [{"name": "C", "methods": [BLANK, "run"]}]}]})
    assert BLANK not in text and "\ufffc" not in text
    assert "**Описание**" not in text
    assert "run" in text


def test_legit_cyrillic_emoji_accent_kept(tmp_path):
    _, _, text = _run(tmp_path, {
        "project_name": "Велан", "version": "1",
        "structure": [{"path": "core/память.py",
                       "description": "café ❤ описание"}]})
    assert "Велан" in text and "core/память.py" in text
    assert "café" in text and "❤" in text


def test_stored_markdown_and_html_escaped(tmp_path):
    _, _, text = _run(tmp_path, {"project_name": "[x](https://evil.example)",
                                 "structure": [{"path": "a.py", "description":
        "![t](https://evil.example/i.png) <img src=x onerror=alert(1)> **b**"}]})
    assert "[x](https://evil.example)" not in text
    assert "![t](" not in text
    assert " <img" not in text  # only the escaped \<img form may appear
    assert "\\[x\\]" in text and "\\<img" in text


def test_code_span_names_not_backslash_mangled(tmp_path):
    _, _, text = _run(tmp_path, {"structure": [{"path": "core/my_mod.py",
        "classes": [{"name": "My_Class"}], "functions": [{"name": "run_now"}]}]})
    assert "`core/my_mod.py`" in text
    assert "`My_Class`" in text and "`run_now`" in text


def test_module_truncation_said_aloud(tmp_path):
    total = j2m.MAX_MODULES + 5
    _, _, text = _run(tmp_path, {"structure": [
        {"path": f"m{i}.py"} for i in range(total)]})
    assert text.count("Модуль:") == j2m.MAX_MODULES
    assert f"показано {j2m.MAX_MODULES} из {total}" in text


def test_item_truncation_said_aloud(tmp_path):
    total = j2m.MAX_ITEMS + 3
    _, _, text = _run(tmp_path, {"structure": [{"path": "a.py", "classes": [
        {"name": f"C{i}"} for i in range(total)]}]})
    assert f"показано {j2m.MAX_ITEMS} из {total}" in text


def test_field_truncation_marked(tmp_path):
    _, _, text = _run(tmp_path, {"structure": [
        {"path": "a.py", "description": "а" * 3000}]})
    assert "…" in text


def test_output_same_as_input_refused(tmp_path):
    src = tmp_path / "in.json"
    payload = json.dumps({"project_name": "P", "structure": []})
    src.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        j2m.convert_json_to_markdown(src, src)
    assert src.read_text(encoding="utf-8") == payload


def test_output_hardlink_to_input_refused(tmp_path):
    src = tmp_path / "in.json"
    payload = json.dumps({"project_name": "P", "structure": []})
    src.write_text(payload, encoding="utf-8")
    hard = tmp_path / "hard.json"
    os.link(src, hard)
    with pytest.raises(ValueError):
        j2m.convert_json_to_markdown(src, hard)
    assert src.read_text(encoding="utf-8") == payload


def test_duplicate_json_keys_refused(tmp_path):
    src = tmp_path / "in.json"
    src.write_text('{"project_name":"honest","project_name":"forged",'
                   '"structure":[]}', encoding="utf-8")
    out = tmp_path / "out.md"
    out.write_text("previous", encoding="utf-8")
    with pytest.raises(ValueError):
        j2m.convert_json_to_markdown(src, out)
    assert out.read_text(encoding="utf-8") == "previous"


def test_non_json_constant_refused(tmp_path):
    src = tmp_path / "in.json"
    src.write_text('{"project_name": NaN, "structure": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        j2m.convert_json_to_markdown(src, tmp_path / "out.md")
