"""Script main guards: forged BaseException must not leak its message.

Probe 2026-12-17: analyze_graph / audit_authorship / audit_group_ids /
debug_memory_test / manual_ingest_test_data caught only Exception, so a
forged KeyboardInterrupt(secret), SystemExit(secret) or custom
BaseException(secret) from driver/record code escaped the guard and the
interpreter printed the secret-bearing traceback/code. HOLES=15/15.
Guards now mirror main.py (Interrupted -> 130), re-raise only
numeric/None SystemExit, and sanitise every other BaseException to a
safe type name with exit 1.
"""
import asyncio
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ["analyze_graph.py", "audit_authorship.py", "audit_group_ids.py",
           "debug_memory_test.py", "manual_ingest_test_data.py"]
SECRET = "SECRET-TOKEN-xyz"


class _Forged(BaseException):
    pass


def _run_guard(monkeypatch, capsys, script, exc):
    def fake_run(coro, *args, **kwargs):
        coro.close()
        raise exc

    monkeypatch.setattr(asyncio, "run", fake_run)
    monkeypatch.setattr(sys, "argv", [script, "--allow-real-scopes"])
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")
    captured = capsys.readouterr()
    assert SECRET not in captured.out
    assert SECRET not in captured.err
    assert SECRET not in repr(caught.value)
    return caught.value.code, captured.err


@pytest.mark.parametrize("script", SCRIPTS)
def test_forged_keyboard_interrupt_interrupted_130(monkeypatch, capsys, script):
    code, err = _run_guard(monkeypatch, capsys, script,
                           KeyboardInterrupt(SECRET))
    assert code == 130
    assert "Interrupted" in err


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("exc", [SystemExit(SECRET), _Forged(SECRET),
                                 RuntimeError(SECRET)])
def test_forged_baseexception_sanitised_exit_1(monkeypatch, capsys, script, exc):
    code, err = _run_guard(monkeypatch, capsys, script, exc)
    assert code == 1
    assert type(exc).__name__ in err


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("exit_code", [3, 0, None])
def test_intentional_system_exit_preserved(monkeypatch, capsys, script,
                                           exit_code):
    code, err = _run_guard(monkeypatch, capsys, script, SystemExit(exit_code))
    assert code == exit_code
    assert err == ""
