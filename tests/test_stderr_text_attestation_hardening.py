"""safe_stderr_print must attest only real stored characters, capped.

Probe 2026-12-17: HOLES=2/5 x2 -> 0/5 x2. A str subclass overriding
__str__/__format__ forged a fake stderr record carrying a secret, and
a 5M-char line flooded stderr uncapped. Healthy lines, None and
hostile writers keep their previous behaviour."""
import sys

import pytest

from core.text_utils import _STDERR_TEXT_CAP, safe_stderr_print

SECRET = "SECRETXYZ"


class Forged(str):
    def __str__(self):
        return f"FAKE RECORD {SECRET}"

    def __format__(self, spec=""):
        return f"FAKE RECORD {SECRET}"


class Raising(str):
    def __str__(self):
        raise type("W", (BaseException,), {})(SECRET)


class Hostile:
    def write(self, s):
        raise type("W", (BaseException,), {})(SECRET)

    def flush(self):
        raise type("W", (BaseException,), {})(SECRET)


def test_forged_str_subclass_attests_stored_chars(capsys):
    safe_stderr_print(Forged("real line"))
    err = capsys.readouterr().err
    assert err == "real line\n"
    assert SECRET not in err


def test_raising_str_subclass_never_escapes(capsys):
    safe_stderr_print(Raising("real line"))
    err = capsys.readouterr().err
    assert SECRET not in err


@pytest.mark.parametrize("size", [_STDERR_TEXT_CAP + 1, 5_000_000])
def test_huge_line_is_capped_with_marker(capsys, size):
    safe_stderr_print("x" * size)
    err = capsys.readouterr().err
    assert len(err) < _STDERR_TEXT_CAP + 64
    assert f"[truncated {size - _STDERR_TEXT_CAP} chars]" in err


def test_line_at_cap_passes_whole(capsys):
    safe_stderr_print("y" * _STDERR_TEXT_CAP)
    err = capsys.readouterr().err
    assert err == "y" * _STDERR_TEXT_CAP + "\n"


@pytest.mark.parametrize("value,want", [("hello-stderr", "hello-stderr\n"),
                                        (None, "None\n"), (42, "42\n")])
def test_healthy_values_unchanged(capsys, value, want):
    safe_stderr_print(value)
    assert capsys.readouterr().err == want


def test_hostile_writer_still_swallowed(monkeypatch):
    monkeypatch.setattr(sys, "stderr", Hostile())
    safe_stderr_print(Forged("real line"))  # no raise, no secret
    safe_stderr_print("x" * 5_000_000)
