"""Unguarded scripts: forged BaseException must not leak (third wave).

Probe 2026-12-17: backup_manifest / erasure_dry_run /
provenance_migration / diagnose / generate_project_map had no
main-guard at all, so a forged KeyboardInterrupt(secret),
SystemExit(secret), custom BaseException(secret) or plain
RuntimeError(secret) escaped and the interpreter printed the
secret-bearing traceback/code. HOLES=20/25, controls clean.
Guards now mirror main.py (Interrupted -> 130), re-raise only
numeric/None SystemExit, and sanitise every other BaseException
to a safe type name with exit 1.
"""
import argparse
import asyncio
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

CASES = [
    ("backup_manifest.py", ["backup_manifest.py", "/tmp", "--verify"]),
    ("erasure_dry_run.py", ["erasure_dry_run.py"]),
    ("provenance_migration.py", ["provenance_migration.py"]),
    ("diagnose.py", ["diagnose.py"]),
    ("generate_project_map.py", ["generate_project_map.py"]),
]
SECRET = "guard3-probe-secret"


class _Forged(BaseException):
    pass


def _run_guard(monkeypatch, capsys, script, argv, exc):
    def fake_run(coro, *args, **kwargs):
        coro.close()
        raise exc

    def fake_parse(self, *args, **kwargs):
        raise exc

    monkeypatch.setattr(asyncio, "run", fake_run)
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", fake_parse)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")
    captured = capsys.readouterr()
    assert SECRET not in captured.out
    assert SECRET not in captured.err
    assert SECRET not in repr(caught.value)
    return caught.value.code, captured.err


@pytest.mark.parametrize("script,argv", CASES)
def test_forged_keyboard_interrupt_interrupted_130(
        monkeypatch, capsys, script, argv):
    code, err = _run_guard(monkeypatch, capsys, script, argv,
                           KeyboardInterrupt(SECRET))
    assert code == 130
    assert "Interrupted" in err


@pytest.mark.parametrize("script,argv", CASES)
@pytest.mark.parametrize("exc", [SystemExit(SECRET), _Forged(SECRET),
                                 RuntimeError(SECRET)])
def test_forged_baseexception_sanitised_exit_1(
        monkeypatch, capsys, script, argv, exc):
    code, err = _run_guard(monkeypatch, capsys, script, argv, exc)
    assert code == 1
    assert type(exc).__name__ in err


@pytest.mark.parametrize("script,argv", CASES)
@pytest.mark.parametrize("exit_code", [3, 0, None])
def test_intentional_system_exit_preserved(
        monkeypatch, capsys, script, argv, exit_code):
    code, err = _run_guard(monkeypatch, capsys, script, argv,
                           SystemExit(exit_code))
    assert code == exit_code
    assert err == ""
