"""Guards: generate_project_map invisible twins / forged completeness.

The 2026-12-15 morning pass bounded the map, but _clean_doc knew only
Cc/Cf: braille-blank/private-use/noncharacter/object-replacement glyphs
in docstrings attested phantom descriptions, a filename with an
invisible suffix minted a twin module rendering as the honest one, a
missing/file root produced an empty map attesting completeness, item
and doc truncation was silent, and --output could overwrite a .py
source (directly or through a hardlink).
"""
import importlib.util
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"

spec = importlib.util.spec_from_file_location(
    "gpm_invisible", SCRIPTS / "generate_project_map.py")
gpm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpm)

B = "\u2800"          # braille blank (So)
CO = "\ue000"         # private use
CN = "\u0378"         # noncharacter / unassigned
FFFC = "\ufffc"       # object replacement
HANGUL = "\u115f"     # Hangul filler
VS = "\ufe0f"         # variation selector
ME = "\u20e3"         # combining enclosing keycap


@pytest.mark.parametrize("glyph", [B, CO, CN, FFFC, HANGUL, VS, ME])
def test_invisible_glyphs_stripped_from_doc(glyph):
    assert gpm._clean_doc(f"hello{glyph}world") == "helloworld"


@pytest.mark.parametrize("glyph", [B, CO, CN, FFFC, HANGUL, VS, ME])
def test_invisible_only_doc_is_empty(glyph):
    assert gpm._clean_doc(glyph * 3) == ""


def test_honest_doc_kept():
    assert gpm._clean_doc("Велан café \U0001f600 ok.") == "Велан café \U0001f600 ok."
    assert gpm._clean_doc("line1\nline2") == "line1\nline2"


def test_invisible_twin_filename_skipped_and_counted(tmp_path):
    (tmp_path / "twin.py").write_text('"""honest"""\n')
    (tmp_path / f"twin{B}.py").write_text('"""twin"""\n')
    (tmp_path / f"twin{CO}.py").write_text('"""twin"""\n')
    result = gpm.analyze_project(tmp_path)
    assert [s["path"] for s in result["structure"]] == ["twin.py"]
    assert result["skipped_files"] == 2


def test_fullwidth_filename_skipped_and_counted(tmp_path):
    (tmp_path / "ｔｗｉｎ.py").write_text('"""twin"""\n')
    (tmp_path / "café.py").write_text('"""honest"""\n')
    result = gpm.analyze_project(tmp_path)
    assert [s["path"] for s in result["structure"]] == ["café.py"]
    assert result["skipped_files"] == 1


def test_invisible_only_module_doc_not_attested(tmp_path):
    (tmp_path / "mod.py").write_text(
        '"""' + B * 5 + '"""\nclass A:\n    """' + CO + '"""\n    pass\n')
    result = gpm.analyze_project(tmp_path)
    entry = result["structure"][0]
    assert entry["description"] == ""
    assert entry["classes"][0]["description"] == ""


def test_missing_or_file_root_refused(tmp_path):
    with pytest.raises(ValueError):
        gpm.analyze_project(tmp_path / "nope")
    f = tmp_path / "mod.py"
    f.write_text("pass\n")
    with pytest.raises(ValueError):
        gpm.analyze_project(f)


def test_truncation_counted_aloud(tmp_path):
    (tmp_path / "big.py").write_text(
        '"""' + "x" * 5000 + '"""\n'
        + "".join(f"def f{i}(): pass\n" for i in range(600)))
    result = gpm.analyze_project(tmp_path)
    entry = result["structure"][0]
    assert len(entry["description"]) == gpm.MAX_DOC_CHARS
    assert len(entry["functions"]) == gpm.MAX_ITEMS
    # 1 doc + 100 dropped functions, said aloud, not silent.
    assert result["truncated_items"] == 101
    assert result["skipped_files"] == 0


def _run_main(root, output):
    return subprocess.run(
        [sys.executable, str(SCRIPTS / "generate_project_map.py"),
         "--root", str(root), "--output", str(output)],
        capture_output=True, text=True, timeout=60)


def test_output_cannot_overwrite_source(tmp_path):
    src = tmp_path / "mod.py"
    src.write_text('"""keep me"""\n')
    proc = _run_main(tmp_path, src)
    assert proc.returncode != 0
    assert src.read_text() == '"""keep me"""\n'


def test_output_hardlink_to_source_refused(tmp_path):
    src = tmp_path / "mod.py"
    src.write_text('"""keep me"""\n')
    link = tmp_path / "out.json"
    os.link(src, link)
    proc = _run_main(tmp_path, link)
    assert proc.returncode != 0
    assert src.read_text() == '"""keep me"""\n'


def test_main_happy_path_still_writes(tmp_path):
    (tmp_path / "mod.py").write_text('"""doc"""\n')
    out = tmp_path / "map.json"
    proc = _run_main(tmp_path, out)
    assert proc.returncode == 0, proc.stderr
    assert '"mod.py"' in out.read_text()
