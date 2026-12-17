"""scripts/test_neo4j.py: forged BaseException must not leak (7th wave).

Probe 2026-12-17 (hidden_files/test-neo4j-guard7-probe-2026-12-17-0428.py):
HOLES=4/4 -- the bare ``raise SystemExit(main())`` let a forged
KeyboardInterrupt/SystemExit/custom BaseException/RuntimeError carrying
a secret escape verbatim; command_provision printed the raw
IsolationRejected message (which may embed the test URI); Container's
dataclass repr included the random password. Legacy archived script
already refuses; app.py/simple_chat_agent.py have no __main__ (ASGI /
library), so nothing to guard there.

Fix mirrors waves 1-6: Interrupted -> 130, only numeric/None SystemExit
re-raised, every other BaseException sanitised to a safe type name,
exit 1; refused is type-only; password field repr=False. Neo4j here is
only the disposable test tool, not a foundation (Velan 2026-12-15).
"""
import argparse
import importlib.util
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SECRET = "SECRET-GUARD7-0428"


class _Forged(BaseException):
    pass


def _run_guard(monkeypatch, capsys, exc):
    def boom(self, argv=None):
        raise exc
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", boom)
    monkeypatch.setattr(sys, "argv", ["test_neo4j.py", "provision"])
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(str(ROOT / "scripts/test_neo4j.py"),
                       run_name="__main__")
    captured = capsys.readouterr()
    assert SECRET not in captured.out
    assert SECRET not in captured.err
    assert SECRET not in repr(caught.value)
    return caught.value.code, captured.err


def test_forged_keyboard_interrupt_130(monkeypatch, capsys):
    code, err = _run_guard(monkeypatch, capsys, KeyboardInterrupt(SECRET))
    assert code == 130
    assert "Interrupted" in err


@pytest.mark.parametrize("exc", [SystemExit(SECRET), _Forged(SECRET),
                                 RuntimeError(SECRET)])
def test_forged_baseexception_sanitised_1(monkeypatch, capsys, exc):
    code, err = _run_guard(monkeypatch, capsys, exc)
    assert code == 1
    assert type(exc).__name__ in err


@pytest.mark.parametrize("code_in", [0, 2, 3, None])
def test_numeric_systemexit_passes(monkeypatch, capsys, code_in):
    code, _ = _run_guard(monkeypatch, capsys, SystemExit(code_in))
    assert code == code_in


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "test_neo4j_guard7", ROOT / "scripts/test_neo4j.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["test_neo4j_guard7"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_container_repr_hides_password():
    mod = _load_module()
    container = mod.Container(name="c", uri="bolt://127.0.0.1:1",
                              password=SECRET)
    assert SECRET not in repr(container)


def test_provision_refused_type_only(monkeypatch, capsys):
    mod = _load_module()
    for name in (mod.ENV_URI, mod.ENV_USER, mod.ENV_PASSWORD):
        monkeypatch.setenv(name, SECRET)

    class _Driver:
        def close(self):
            pass
    monkeypatch.setattr(mod.GraphDatabase, "driver",
                        staticmethod(lambda *a, **k: _Driver()))

    def refuse(*a, **k):
        raise mod.IsolationRejected(SECRET)
    monkeypatch.setattr(mod, "provision_marker_sync", refuse)
    args = argparse.Namespace(run_id="x")
    assert mod.command_provision(args) == 3
    captured = capsys.readouterr()
    assert SECRET not in captured.out
    assert SECRET not in captured.err
    assert "IsolationRejected" in captured.err


def test_legacy_archived_refuses(capsys):
    with pytest.raises(SystemExit) as caught:
        runpy.run_path(
            str(ROOT / "scripts/legacy/new_features_pre_refactor.py"),
            run_name="__main__")
    assert "archived" in str(caught.value.code)
