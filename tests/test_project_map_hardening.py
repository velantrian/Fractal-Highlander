"""Guards for the project-map pipeline (2026-12-15).

generate_project_map + json_to_markdown_manifest were untouched: a root
under a ``tests/`` component mapped to nothing, symlinked outside code was
pulled in, docstrings were unbounded, and stored text could forge Markdown
headings in the manifest.
"""
import importlib.util
import json
import os
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gpm = _load("generate_project_map.py", "gpm_hardening")
j2m = _load("json_to_markdown_manifest.py", "j2m_hardening")


def test_root_under_ignored_name_still_maps(tmp_path):
    root = tmp_path / "tests" / "proj"
    root.mkdir(parents=True)
    (root / "a.py").write_text('"""doc"""\nimport core.x\ndef f(): pass\n')
    (root / "tests").mkdir()
    (root / "tests" / "t.py").write_text("def g(): pass\n")
    result = gpm.analyze_project(root)
    assert [s["path"] for s in result["structure"]] == ["a.py"]
    assert result["structure"][0]["dependencies"] == ["core.x"]


def test_symlinks_and_oversized_skipped_honestly(tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text('"""OUTSIDE"""\ndef leak(): pass\n')
    root = tmp_path / "proj"
    root.mkdir()
    (root / "a.py").write_text('"""' + "x" * 5000 + '"""\n')
    os.symlink(outside, root / "linked.py")
    (root / "big.py").write_text('"""' + "y" * (gpm.MAX_FILE_BYTES + 1) + '"""\n')
    result = gpm.analyze_project(root)
    assert [s["path"] for s in result["structure"]] == ["a.py"]
    assert len(result["structure"][0]["description"]) == gpm.MAX_DOC_CHARS
    assert result["skipped_files"] == 2


def test_relative_imports_resolved(tmp_path):
    pkg = tmp_path / "core"
    pkg.mkdir()
    (pkg / "mod.py").write_text(
        "from . import sibling\nfrom .sub import thing\nimport core.other\n")
    result = gpm.analyze_project(tmp_path)
    deps = result["structure"][0]["dependencies"]
    assert deps == ["core.sibling", "core.sub", "core.other"]


def test_manifest_cannot_forge_headings(tmp_path):
    src = tmp_path / "in.json"
    src.write_text(json.dumps({
        "project_name": "X\n# forged", "version": "1",
        "structure": [{"path": "a.py`\n# forged", "description": "d\n## forged",
                       "classes": [], "functions": [],
                       "dependencies": ["core.x", "scoreboard"]}],
    }), encoding="utf-8")
    out = tmp_path / "out.md"
    j2m.convert_json_to_markdown(src, out)
    text = out.read_text(encoding="utf-8")
    assert "\n# forged" not in text and "\n## forged" not in text
    assert "core.x" in text and "scoreboard" not in text


def test_malformed_map_fails_before_writing(tmp_path):
    src = tmp_path / "in.json"
    out = tmp_path / "out.md"
    out.write_text("previous", encoding="utf-8")
    for payload in ('{"project_name": "X"}', '[1,2]',
                    '{"structure": [{"path": 3}]}'):
        src.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError):
            j2m.convert_json_to_markdown(src, out)
        assert out.read_text(encoding="utf-8") == "previous"


def test_symlinked_output_refused(tmp_path):
    src = tmp_path / "in.json"
    src.write_text('{"project_name":"X","version":"1","structure":[]}',
                   encoding="utf-8")
    target = tmp_path / "target.md"
    target.write_text("keep", encoding="utf-8")
    link = tmp_path / "link.md"
    os.symlink(target, link)
    with pytest.raises(ValueError):
        j2m.convert_json_to_markdown(src, link)
    assert target.read_text(encoding="utf-8") == "keep"
