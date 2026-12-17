"""Remaining script main guards: forged BaseException must not leak.

Probe 2026-12-17 (second wave): debug_chat / diagnose_full /
diagnose_schema / graph_health / manual_chat_api caught only Exception
(and re-raised any SystemExit), so a forged KeyboardInterrupt(secret),
SystemExit(secret) or custom BaseException(secret) from driver/record
code escaped the guard and the interpreter printed the secret-bearing
traceback/code. HOLES=15/25, controls clean. Guards now mirror main.py
(Interrupted -> 130), re-raise only numeric/None SystemExit, and
sanitise every other BaseException to a safe type name with exit 1.
"""
import asyncio
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import _api_client  # noqa: E402
import _diagnostics  # noqa: E402

CASES = [
    ("debug_chat.py", ["debug_chat.py", "query"]),
    ("diagnose_full.py", ["diagnose_full.py"]),
    ("diagnose_schema.py", ["diagnose_schema.py"]),
    ("graph_health.py", ["graph_health.py"]),
    ("manual_chat_api.py", ["manual_chat_api.py", "--allow-real-memory"]),
]
SECRET = "SECRET-LEAK-0400"


class _Forged(BaseException):
    pass


def _run_guard(monkeypatch, capsys, script, argv, exc):
    def raiser(*args, **kwargs):
        raise exc

    def fake_run(coro, *args, **kwargs):
        coro.close()
        raise exc

    monkeypatch.setattr(asyncio, "run", fake_run)
    monkeypatch.setattr(_diagnostics, "neo4j_driver_from_env", raiser)
    monkeypatch.setattr(_api_client, "require_real_memory_ack", raiser)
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
