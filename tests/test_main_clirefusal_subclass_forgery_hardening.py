"""Forged CliRefusal subclass must not print its message (2026-12-17).

CliRefusal is the typed trust channel main() prints; a subclass raised
by a lower layer carrying a plain (non-credential-shaped) secret was
printed verbatim. Exact type only, mirroring the MCP typed errors.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

import main as cli

SECRET = "PLAINSECRET-xyz-12345"


def _run(monkeypatch, capsys, exc):
    async def boom(args):
        raise exc
    parser = argparse.ArgumentParser()
    parser.set_defaults(func=boom)
    monkeypatch.setattr(cli, "build_parser", lambda: parser)
    monkeypatch.setattr(sys, "argv", ["main"])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    return caught.value.code, capsys.readouterr().err


def test_exact_clirefusal_still_prints_operator_message(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys,
                     cli.CliRefusal("Refusing: /tmp/x is not a regular file"))
    assert code == 1
    assert "Refusing: /tmp/x is not a regular file" in err


def test_forged_subclass_secret_not_printed(monkeypatch, capsys):
    class Forged(cli.CliRefusal):
        pass
    code, err = _run(monkeypatch, capsys, Forged(SECRET))
    assert code == 1
    assert SECRET not in err


def test_forged_subclass_of_subclass_not_printed(monkeypatch, capsys):
    class Forged(cli.CliRefusal):
        pass
    class Forged2(Forged):
        pass
    code, err = _run(monkeypatch, capsys, Forged2(SECRET))
    assert code == 1
    assert SECRET not in err


def test_forged_string_systemexit_still_type_only(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys, SystemExit(SECRET))
    assert code == 1
    assert SECRET not in err


def test_numeric_systemexit_preserved(monkeypatch, capsys):
    code, err = _run(monkeypatch, capsys, SystemExit(3))
    assert code == 3
    assert err == ""
