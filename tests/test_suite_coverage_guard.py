"""Suite-coverage guard: no test file may silently fall out of every run.

History: hardening passes repeatedly found test files absent from
``tests/contract_suite.txt`` (adaptive_answer, verifier, telemetry, ...),
and on 2026-12-15 five files (duet verifier hardening + four ladybug lab
guards: cycle atomicity, diamond resurrection, raw-write gate, tombstone)
were in no Makefile target at all -- 55 passing tests whose regressions
no regular run would ever see.  This guard makes that state fail loudly:
every ``tests/test_*.py`` must be listed exactly once, either in the
contract suite or in the Makefile ``test-lab`` recipe, and every listed
path must exist.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = ROOT / "tests"


def _contract_entries() -> list[str]:
    lines = (TESTS_DIR / "contract_suite.txt").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def _lab_entries() -> list[str]:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
    entries: list[str] = []
    in_lab = False
    for line in makefile:
        if line.startswith("test-lab:"):
            in_lab = True
            continue
        if in_lab:
            if line.startswith("\t") or entries and line.rstrip().endswith("\\"):
                entries.extend(re.findall(r"tests/test_[\w]+\.py", line))
                if not line.rstrip().endswith("\\"):
                    break
            elif line.strip():
                break
    return entries


def test_every_test_file_is_in_exactly_one_suite():
    on_disk = {f"tests/{p.name}" for p in TESTS_DIR.glob("test_*.py")}
    contract = _contract_entries()
    lab = _lab_entries()
    covered = set(contract) | set(lab)
    orphans = sorted(on_disk - covered)
    assert not orphans, (
        "test files in no suite (add to tests/contract_suite.txt, or to "
        f"Makefile test-lab if they need the ladybug backend): {orphans}"
    )
    overlap = sorted(set(contract) & set(lab))
    assert not overlap, f"test files run twice (contract + lab): {overlap}"


def test_suite_entries_exist_and_are_unique():
    for name, entries in (("contract", _contract_entries()), ("lab", _lab_entries())):
        assert entries, f"{name} suite parsed as empty -- guard would be vacuous"
        duplicates = sorted({e for e in entries if entries.count(e) > 1})
        assert not duplicates, f"{name} suite lists duplicates: {duplicates}"
        missing = [e for e in entries if not (ROOT / e).is_file()]
        assert not missing, f"{name} suite lists missing files: {missing}"
        malformed = [e for e in entries if not re.fullmatch(r"tests/test_[\w]+\.py", e)]
        assert not malformed, f"{name} suite has malformed entries: {malformed}"
