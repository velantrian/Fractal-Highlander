"""json_to_markdown_manifest twin/duplicate attestation hardening.

Probe 2026-12-17 (hidden_files/manifest-twin-duplicate-probe-2026-12-17-0045.py):
an exact duplicate module path rendered twice, a Cyrillic/leet/case twin
module rendered beside the honest one with nothing said, twin class names
likewise, and a dependency headed by a look-alike internal root
("c\\u043ere.memory") was silently dropped from the internal links.
Exact rendered module repeats now refuse before writing; look-alike
distinct spellings flag aloud (flag-only, never merged/refused — two such
files/classes can honestly coexist); a twin-headed dependency is flagged
and still not counted as an internal link.
"""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
_spec = importlib.util.spec_from_file_location(
    "j2m_twin", SCRIPTS / "json_to_markdown_manifest.py")
j2m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(j2m)

CYR_O = "\u043e"


def _run(tmp_path, payload):
    src = tmp_path / "in.json"
    src.write_text(json.dumps(payload), encoding="utf-8")
    out = tmp_path / "out.md"
    j2m.convert_json_to_markdown(src, out)
    return out.read_text(encoding="utf-8")


def test_exact_duplicate_module_refused_before_writing(tmp_path):
    src = tmp_path / "in.json"
    src.write_text(json.dumps({"structure": [
        {"path": "core/memory.py"}, {"path": "core/memory.py"}]}),
        encoding="utf-8")
    out = tmp_path / "out.md"
    out.write_text("previous", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate module path"):
        j2m.convert_json_to_markdown(src, out)
    assert out.read_text(encoding="utf-8") == "previous"


def test_invisible_strip_duplicate_module_refused(tmp_path):
    with pytest.raises(ValueError, match="duplicate module path"):
        _run(tmp_path, {"structure": [
            {"path": "core/memory.py"},
            {"path": "core/memory\u2800.py"}]})


@pytest.mark.parametrize("twin", [
    f"c{CYR_O}re/memory.py",   # Cyrillic homoglyph
    "core/mem0ry.py",          # O/0
    "core/Memory.py",          # case only: flag, never refuse/merge
    "ｃore/memory.py",          # fullwidth
])
def test_twin_module_flagged_not_merged(tmp_path, twin):
    text = _run(tmp_path, {"structure": [
        {"path": "core/memory.py"}, {"path": twin}]})
    assert "Визуальные двойники (модули)" in text
    assert text.count("Модуль:") == 2  # both entries still attested


def test_honest_distinct_modules_unflagged(tmp_path):
    text = _run(tmp_path, {"structure": [
        {"path": "core/memory.py"}, {"path": "core/память.py"},
        {"path": "core/burn.py"}, {"path": "core/bum.py"}]})
    assert "двойник" not in text.lower()


def test_twin_class_and_function_flagged(tmp_path):
    text = _run(tmp_path, {"structure": [{"path": "a.py",
        "classes": [{"name": "Memory"}, {"name": f"Mem{CYR_O}ry"}],
        "functions": [{"name": "load"}, {"name": "10ad"}]}]})
    assert "Визуальные двойники (классы)" in text
    assert "Визуальные двойники (функции)" in text


def test_exact_redefinition_and_cross_module_class_unflagged(tmp_path):
    text = _run(tmp_path, {"structure": [
        {"path": "a.py", "classes": [{"name": "Memory"},
                                     {"name": "Memory"}]},
        {"path": "b.py", "classes": [{"name": "Memory"}]}]})
    assert "двойник" not in text.lower()


def test_twin_headed_dependency_flagged_not_internal(tmp_path):
    text = _run(tmp_path, {"structure": [{"path": "a.py", "dependencies": [
        f"c{CYR_O}re.memory", "core.memory", "core.memory"]}]})
    assert "Зависимость-двойник внутренней" in text
    assert text.count("core.memory") == 1  # deduped link, warning is twin
    assert "- **Связи**: core.memory\n" in text


def test_twin_warnings_capped_and_counted(tmp_path):
    structure = []
    for i in range(30):
        structure.append({"path": f"core/memory{i}.py"})
        structure.append({"path": f"core/mem{CYR_O}ry{i}.py"})
    text = _run(tmp_path, {"structure": structure})
    assert text.count("Визуальные двойники (модули)") == \
        j2m.MAX_TWIN_WARNINGS
    assert f"показано {j2m.MAX_TWIN_WARNINGS} из 30" in text


def test_twin_key_exemplars_match_central_identity_key():
    # Drift guard for the standalone mirror: exemplar homoglyph/leet/case
    # pairs must agree with core.access_gate._identity_key. Fullwidth is
    # the documented extra (NFKC here; central entry guards refuse it).
    from core.access_gate import _identity_key
    pairs = [("core", f"c{CYR_O}re"), ("Memory", "memory"),
             ("mem0ry", "memory"), ("l1", "I1"), ("ace", "\u0430\u0441\u0435"),
             ("burn", "bum"), ("память", "memory")]
    for a, b in pairs:
        assert (j2m._twin_key(a) == j2m._twin_key(b)) == \
            (_identity_key(a) == _identity_key(b)), (a, b)
