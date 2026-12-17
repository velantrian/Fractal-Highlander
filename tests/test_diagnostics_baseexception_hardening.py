"""Sync diagnostics vs driver-raised BaseException (2026-12-17).

bounded_await converts a driver KeyboardInterrupt/SystemExit into
RuntimeError(safe_type_name) so it cannot kill the process, bypass
callers' except Exception, or leak its message in a traceback. The sync
helpers in scripts/_diagnostics.py had no such mirror: a forged
interrupt from rec.data(), the record stream, bounded_rows iteration or
session.run escaped verbatim with its secret-bearing message (probe
HOLES=5/5). Honest Exceptions still propagate unchanged.
"""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from _diagnostics import bounded_rows, print_records, run_read_query  # noqa: E402

SECRET = "SECRET-TOKEN-XYZ"


class ForgedInterrupt(KeyboardInterrupt):
    pass


class ForgedExit(SystemExit):
    pass


class _BadRec:
    def data(self):
        raise ForgedInterrupt(SECRET)


class _ExactRec:
    def data(self):
        raise KeyboardInterrupt(SECRET)


def test_print_records_forged_interrupt_row_is_unreadable(capsys):
    print_records([{"a": 1}, _BadRec(), {"b": 2}])
    out = capsys.readouterr().out
    assert "'a': 1" in out and "'b': 2" in out
    assert "(unreadable record)" in out
    assert SECRET not in out


def test_print_records_exact_interrupt_row_is_unreadable(capsys):
    print_records([_ExactRec()])
    out = capsys.readouterr().out
    assert "(unreadable record)" in out
    assert SECRET not in out


def test_print_records_forged_exit_stream_converted():
    def stream():
        yield {"a": 1}
        raise ForgedExit(SECRET)

    with pytest.raises(RuntimeError) as caught:
        print_records(stream())
    assert SECRET not in str(caught.value)


def test_bounded_rows_forged_interrupt_stream_converted():
    def stream():
        yield {"a": 1}
        raise ForgedInterrupt(SECRET)

    with pytest.raises(RuntimeError) as caught:
        bounded_rows(stream(), 10)
    assert SECRET not in str(caught.value)


def test_run_read_query_forged_interrupt_converted():
    class BadSession:
        def run(self, query):
            raise ForgedInterrupt(SECRET)

    with pytest.raises(RuntimeError) as caught:
        run_read_query(BadSession(), "MATCH (n) RETURN n")
    assert SECRET not in str(caught.value)


def test_honest_exceptions_propagate_unchanged():
    def stream():
        yield {"a": 1}
        raise ValueError("honest driver error")

    with pytest.raises(ValueError, match="honest driver error"):
        bounded_rows(stream(), 10)

    class HonestSession:
        def run(self, query):
            raise ValueError("honest query error")

    with pytest.raises(ValueError, match="honest query error"):
        run_read_query(HonestSession(), "MATCH (n) RETURN n")


def test_honest_paths_unchanged(capsys):
    print_records([{"a": 1}])
    assert "'a': 1" in capsys.readouterr().out
    rows, truncated = bounded_rows([{"a": 1}], 10)
    assert rows == [{"a": 1}] and truncated is False
    rows, truncated = bounded_rows(iter([{"a": 1}, {"b": 2}]), 1)
    assert rows == [{"a": 1}] and truncated is True
