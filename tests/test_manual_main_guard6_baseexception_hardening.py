"""Manual scripts + main.py: forged BaseException must not leak (6th wave).

Probe 2026-12-17 (hidden_files/manual-main-guard6-probe-2026-12-17-0416.py):
HOLES=17/30. scripts/manual/* had bare or Exception-only guards, so a
forged KeyboardInterrupt(secret), SystemExit(secret) or custom
BaseException(secret) escaped; chat_memory_v2/chat_stability also
printed the raw (inert-only) RuntimeError message. main.py printed
intentional refusals as string-coded SystemExit, indistinguishable
from a forged SystemExit(secret), and let custom BaseExceptions out.

Fix: manual guards mirror waves 1-5 (Interrupted -> 130, only
numeric/None SystemExit re-raised, every other BaseException
sanitised to a safe type name, exit 1; inner chat errors type-only).
main.py refusals are now the typed CliRefusal(SystemExit) -- direct
cmd_* callers keep the SystemExit contract, main() prints the refusal
as one sanitised line, a forged string SystemExit or custom
BaseException is type-only. Ordinary Exception in main() keeps the
deliberate redacted-message line (credential patterns redacted).
"""
import asyncio
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import main as cli  # noqa: E402

CASES = [
    ("scripts/manual/chat_memory_v2.py", ["x", "--allow-real-memory"]),
    ("scripts/manual/chat_stability.py", ["x", "--allow-real-memory"]),
    ("scripts/manual/ingest_smoke.py", ["x"]),
    ("scripts/manual/linking_live.py", ["x"]),
]
SECRET = "SECRET_MARKER_XYZ"


class _Forged(BaseException):
    pass


def _run_guard(monkeypatch, capsys, rel, argv, exc):
    def fake_run(coro, *args, **kwargs):
        coro.close()
        raise exc

    monkeypatch.setattr(asyncio, "run", fake_run)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(ROOT / rel), run_name="__main__")
    captured = capsys.readouterr()
    assert SECRET not in captured.out
    assert SECRET not in captured.err
    assert SECRET not in repr(caught.value)
    return caught.value.code, captured.err


@pytest.mark.parametrize("rel,argv", CASES)
def test_manual_forged_keyboard_interrupt_130(monkeypatch, capsys, rel, argv):
    code, err = _run_guard(monkeypatch, capsys, rel, argv,
                           KeyboardInterrupt(SECRET))
    assert code == 130
    assert "Interrupted" in err


@pytest.mark.parametrize("rel,argv", CASES)
@pytest.mark.parametrize("exc", [SystemExit(SECRET), _Forged(SECRET),
                                 RuntimeError(SECRET)])
def test_manual_forged_baseexception_sanitised_1(
        monkeypatch, capsys, rel, argv, exc):
    code, err = _run_guard(monkeypatch, capsys, rel, argv, exc)
    assert code == 1
    assert type(exc).__name__ in err


@pytest.mark.parametrize("rel,argv", CASES)
@pytest.mark.parametrize("exit_code", [3, 0, None])
def test_manual_intentional_system_exit_preserved(
        monkeypatch, capsys, rel, argv, exit_code):
    code, err = _run_guard(monkeypatch, capsys, rel, argv,
                           SystemExit(exit_code))
    assert code == exit_code
    assert err == ""


def _run_main(monkeypatch, capsys, exc):
    async def fail(_args):
        raise exc

    monkeypatch.setattr(
        cli, "build_parser",
        lambda: SimpleNamespace(
            parse_args=lambda: SimpleNamespace(func=fail)))
    with pytest.raises(SystemExit) as caught:
        cli.main()
    captured = capsys.readouterr()
    assert SECRET not in captured.out
    assert SECRET not in captured.err
    assert SECRET not in repr(caught.value)
    return caught.value.code, captured.err


def test_main_forged_keyboard_interrupt_130(monkeypatch, capsys):
    code, err = _run_main(monkeypatch, capsys, KeyboardInterrupt(SECRET))
    assert code == 130
    assert "Interrupted" in err


@pytest.mark.parametrize("exc", [SystemExit(SECRET), _Forged(SECRET)])
def test_main_forged_baseexception_type_only_1(monkeypatch, capsys, exc):
    code, err = _run_main(monkeypatch, capsys, exc)
    assert code == 1
    assert type(exc).__name__ in err


@pytest.mark.parametrize("exit_code", [3, 0, None])
def test_main_intentional_system_exit_preserved(
        monkeypatch, capsys, exit_code):
    code, err = _run_main(monkeypatch, capsys, SystemExit(exit_code))
    assert code == exit_code
    assert err == ""


def test_main_typed_refusal_printed_sanitised_1(monkeypatch, capsys):
    code, err = _run_main(
        monkeypatch, capsys,
        cli.CliRefusal("Refusing: --query must be visible"))
    assert code == 1
    assert "Refusing: --query must be visible" in err
    assert err.count("\n") == 1


def test_cmd_refusal_is_typed_system_exit():
    # Direct cmd_* callers keep the old SystemExit contract.
    with pytest.raises(cli.CliRefusal, match="Refusing destructive clear"):
        asyncio.run(cli.cmd_clear(SimpleNamespace(confirm="nope")))
    with pytest.raises(SystemExit, match="Refusing destructive clear"):
        asyncio.run(cli.cmd_clear(SimpleNamespace(confirm="nope")))
