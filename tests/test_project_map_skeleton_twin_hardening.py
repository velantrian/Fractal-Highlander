"""Guards: generate_project_map skeleton-twin module identities.

Invisible/NFKC twins were closed earlier, but visual skeleton twins
were attested beside the honest module with skipped=0 (probed
2026-12-17): Cyrillic сore/access_gate.py next to core/access_gate.py,
too1.py/t00l.py next to tool.py. A reader of the map cannot tell
which spelling is the honest module, so a collision attests neither
and counts both skipped. A lone homoglyph name (no twin in the tree)
is honest and stays mapped verbatim. Also: _collect_py_files stored
every path before the MAX_FILES cap, so a huge tree blew up memory
before the bound applied; the capped collect stores only the prefix
and counts the overflow.
"""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"

spec = importlib.util.spec_from_file_location(
    "gpm_skeleton", SCRIPTS / "generate_project_map.py")
gpm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpm)

CYR_C = "с"   # Cyrillic small es, renders as Latin c
CYR_A = "а"   # Cyrillic small a
CYR_O = "о"   # Cyrillic small o


def _write(root, rel):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('"""m"""\n')
    return path


def _paths(result):
    return [s["path"] for s in result["structure"]]


def test_cyrillic_dir_twin_attests_neither(tmp_path):
    _write(tmp_path, "core/access_gate.py")
    _write(tmp_path, f"{CYR_C}ore/access_gate.py")
    _write(tmp_path, "core/other.py")
    result = gpm.analyze_project(tmp_path)
    assert _paths(result) == ["core/other.py"]
    assert result["skipped_files"] == 2


def test_cyrillic_stem_twin_attests_neither(tmp_path):
    _write(tmp_path, "core/access_gate.py")
    _write(tmp_path, f"core/{CYR_A}ccess_gate.py")
    _write(tmp_path, f"core/access_g{CYR_A}te.py")
    result = gpm.analyze_project(tmp_path)
    assert _paths(result) == []
    assert result["skipped_files"] == 3


def test_same_script_digit_twins_attest_neither(tmp_path):
    _write(tmp_path, "core/tool.py")
    _write(tmp_path, "core/too1.py")   # 1 for l
    _write(tmp_path, "core/t00l.py")   # 0 for o
    result = gpm.analyze_project(tmp_path)
    assert _paths(result) == []
    assert result["skipped_files"] == 3


def test_case_twin_attests_neither(tmp_path):
    _write(tmp_path, "core/Tool.py")
    _write(tmp_path, "core/tool.py")
    result = gpm.analyze_project(tmp_path)
    assert _paths(result) == []
    assert result["skipped_files"] == 2


def test_lone_homoglyph_module_kept_verbatim(tmp_path):
    _write(tmp_path, f"{CYR_C}ore/modul.py")
    _write(tmp_path, "core/tool.py")
    result = gpm.analyze_project(tmp_path)
    assert sorted(_paths(result)) == sorted(
        [f"{CYR_C}ore/modul.py", "core/tool.py"])
    assert result["skipped_files"] == 0


def test_distinct_names_not_twins(tmp_path):
    # Extra digit, s/5 and z/2 stay distinct identities (central
    # registry judgement), as do burn/bum-style near names.
    for name in ("access_gate.py", "access_gate1.py", "s5.py", "ss.py",
                 "z2.py", "zz.py", "burn.py", "bum.py"):
        _write(tmp_path, f"core/{name}")
    result = gpm.analyze_project(tmp_path)
    assert len(result["structure"]) == 8
    assert result["skipped_files"] == 0


def test_twin_key_mirrors_central_exemplars():
    # Exemplar pairs from core.access_gate._identity_key's contract.
    assert gpm._twin_key("l1") == gpm._twin_key("I1")
    assert gpm._twin_key("O0") == gpm._twin_key("00")
    assert gpm._twin_key("a") == gpm._twin_key(CYR_A)
    assert gpm._twin_key("Wife") == gpm._twin_key("wife")
    assert gpm._twin_key("s5") != gpm._twin_key("ss")
    assert gpm._twin_key("z2") != gpm._twin_key("zz")


def test_collect_limit_stores_prefix_counts_overflow(tmp_path):
    for i in range(10):
        _write(tmp_path, f"mod_{i:02d}.py")
    found, overflow = gpm._collect_py_files(tmp_path, limit=4)
    assert [p.name for p in found] == [f"mod_{i:02d}.py" for i in range(4)]
    assert overflow == 6
    found_all, overflow_all = gpm._collect_py_files(tmp_path)
    assert len(found_all) == 10
    assert overflow_all == 0


def test_analyze_overflow_counted_as_skipped(tmp_path, monkeypatch):
    for i in range(6):
        _write(tmp_path, f"mod_{i}.py")
    monkeypatch.setattr(gpm, "MAX_FILES", 4)
    result = gpm.analyze_project(tmp_path)
    assert len(result["structure"]) == 4
    assert result["skipped_files"] == 2
