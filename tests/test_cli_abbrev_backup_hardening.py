"""Exact CLI flags everywhere: no abbreviation into mutation or real memory.

Covers the parsers the 06:52 pass missed: queries/dedupe (--app),
queries/dedupe_entities, scripts/backup_manifest (--cre wrote a manifest,
direct invocation crashed on import, tamper printed a raw traceback),
scripts/test_neo4j subparsers (--tar/--run), and the manual clients whose
--allow-real-memory acknowledgement accepted --allow.
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(argv, cwd=ROOT):
    return subprocess.run([sys.executable, *argv], cwd=cwd,
                          capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("argv", [
    ["-m", "queries.dedupe", "--app"],
    ["-m", "queries.dedupe", "--purge-deleted-days", "1"],  # no --apply
    ["-m", "queries.dedupe", "--apply", "--purge-deleted-days", "0"],
    ["-m", "queries.dedupe", "--apply"],  # disabled: fail before connect
    ["-m", "queries.dedupe_entities", "--app"],
    ["scripts/test_upload_chat_stability.py", "--allow"],
    ["scripts/manual/chat_memory_v2.py", "--allow"],
    ["scripts/manual/chat_stability.py", "--allow"],
    ["scripts/test_neo4j.py", "acceptance", "--tar", "x"],
    ["scripts/test_neo4j.py", "provision", "--run", "x"],
])
def test_no_flag_abbreviation_or_silent_purge(argv):
    r = _run(argv)
    assert r.returncode == 2, (argv, r.stdout, r.stderr)
    assert "Traceback" not in r.stderr


def test_backup_manifest_direct_invocation_and_exact_flags(tmp_path):
    (tmp_path / "a.txt").write_text("hi", encoding="utf-8")
    script = str(ROOT / "scripts" / "backup_manifest.py")
    # Abbreviation must not write a manifest; direct run from elsewhere.
    r = _run([script, str(tmp_path), "--cre"], cwd=tmp_path)
    assert r.returncode == 2
    assert not (tmp_path / "fractal-backup-manifest.json").exists()
    r = _run([script, str(tmp_path), "--create"], cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "fractal-backup-manifest.json").exists()
    # Tamper: one honest bounded line, exit 1, no traceback.
    (tmp_path / "a.txt").write_text("tampered\nFORGED", encoding="utf-8")
    r = _run([script, str(tmp_path), "--verify"], cwd=tmp_path)
    assert r.returncode == 1
    assert "modified=['a.txt']" in r.stderr
    assert "Traceback" not in r.stderr and r.stderr.count("\n") == 1
