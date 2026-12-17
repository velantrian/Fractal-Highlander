"""Non-script entrypoints: forged BaseException must not leak (fifth wave).

Probe 2026-12-17 (hidden_files/entrypoint-main-guard5-probe-2026-12-17-0412.py):
layers/l1/l2/l3, queries/dedupe/dedupe_entities/quality_check/
search_strategies, visualization_export, benchmark and mcp_server had
bare __main__ guards, so a forged KeyboardInterrupt(secret),
SystemExit(secret), custom BaseException(secret) or plain
RuntimeError(secret) escaped and the interpreter printed the
secret-bearing traceback/code. HOLES=40/40, numeric-exit controls
clean. Guards now mirror the scripts waves: Interrupted -> 130,
only numeric/None SystemExit re-raised, every other BaseException
sanitised to a safe type name with exit 1. The l2/l3 usage message
(static text, no secret) stays outside the wrapper and is preserved.
"""
import asyncio
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

CASES = [
    ("layers/l1_consolidation.py", ["l1"]),
    ("layers/l2_semantic.py", ["l2", "entity"]),
    ("layers/l3_fractal.py", ["l3", "entity"]),
    ("queries/dedupe.py", ["dedupe"]),
    ("queries/dedupe_entities.py", ["dedupe_entities"]),
    ("queries/quality_check.py", ["quality"]),
    ("queries/search_strategies.py", ["search"]),
    ("visualization/visualization_export.py", ["viz"]),
    ("benchmarks/benchmark.py", ["bench"]),
    ("mcp_server/server.py", ["mcp"]),
]
SECRET = "guard5-secret-must-not-print"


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
def test_forged_keyboard_interrupt_interrupted_130(
        monkeypatch, capsys, rel, argv):
    code, err = _run_guard(monkeypatch, capsys, rel, argv,
                           KeyboardInterrupt(SECRET))
    assert code == 130
    assert "Interrupted" in err


@pytest.mark.parametrize("rel,argv", CASES)
@pytest.mark.parametrize("exc", [SystemExit(SECRET), _Forged(SECRET),
                                 RuntimeError(SECRET)])
def test_forged_baseexception_sanitised_exit_1(
        monkeypatch, capsys, rel, argv, exc):
    code, err = _run_guard(monkeypatch, capsys, rel, argv, exc)
    assert code == 1
    assert type(exc).__name__ in err


@pytest.mark.parametrize("rel,argv", CASES)
@pytest.mark.parametrize("exit_code", [3, 0, None])
def test_intentional_system_exit_preserved(
        monkeypatch, capsys, rel, argv, exit_code):
    code, err = _run_guard(monkeypatch, capsys, rel, argv,
                           SystemExit(exit_code))
    assert code == exit_code
    assert err == ""


@pytest.mark.parametrize("rel", ["layers/l2_semantic.py",
                                 "layers/l3_fractal.py"])
def test_usage_message_preserved(monkeypatch, capsys, rel):
    monkeypatch.setattr(sys, "argv", ["prog"])
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(ROOT / rel), run_name="__main__")
    assert "usage:" in str(caught.value.code)
