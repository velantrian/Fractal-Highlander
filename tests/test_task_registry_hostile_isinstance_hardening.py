"""Hardening: hostile __class__ vs task_registry name/error-type gates.

isinstance(name, str) in _sanitize_name and isinstance(error_type, str)
in _on_done consulted __class__, so a hostile property raising
KeyboardInterrupt/SystemExit/custom BaseException escaped verbatim with
its secret (killing the done-callback in _on_done), and a __class__=str
spoof passed isinstance only to crash raw in _clean_label's
str.__getitem__ (probe HOLES=8/12 x2, 2026-12-17). Classification is by
real type now; real str subclasses still clean through the base class,
honest names and error types are unchanged.
"""
import pytest

from core import task_registry as tr

SECRET = "SECRET-LEAK-0734"


class _Custom(BaseException):
    pass


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


@pytest.mark.parametrize(
    "exc", [KeyboardInterrupt, SystemExit, _Custom, RuntimeError])
def test_sanitize_hostile_class_fails_closed_clean(exc):
    with pytest.raises(TypeError, match="task name must be a string") as caught:
        tr._sanitize_name(_hostile(exc))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("spoof", [str, dict, list])
def test_sanitize_spoofed_class_fails_closed(spoof):
    class Spoof:
        @property
        def __class__(self):
            return spoof
    with pytest.raises(TypeError, match="^task name must be a string or None$"):
        tr._sanitize_name(Spoof())


def test_sanitize_honest_controls():
    assert tr._sanitize_name(None) is None
    assert tr._sanitize_name("verify:job-1") == "verify:job-1"

    class MyStr(str):
        pass
    assert tr._sanitize_name(MyStr("verify")) == "verify"
    with pytest.raises(TypeError, match="task name must be a string"):
        tr._sanitize_name(123)


class _FakeTask:
    def __init__(self, exc):
        self._exc = exc

    def cancelled(self):
        return False

    def exception(self):
        return self._exc

    def get_name(self):
        return "verify:1"


def _exc_with_name(name_obj):
    class Meta(type):
        @property
        def __name__(cls):
            return name_obj

    class E(Exception, metaclass=Meta):
        pass
    return E("x")


def _on_done_logged(monkeypatch, exc):
    logged = []
    monkeypatch.setattr(
        tr, "_safe_log", lambda level, *a, **k: logged.append((level, a)))
    tr._on_done(_FakeTask(exc))
    assert logged, "done-callback must still log the failure"
    return logged[0][1][-1]


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit, _Custom, RuntimeError])
def test_on_done_hostile_error_type_degrades(monkeypatch, exc):
    assert _on_done_logged(monkeypatch, _exc_with_name(_hostile(exc))) == "Exception"


@pytest.mark.parametrize("spoof", [str, dict])
def test_on_done_spoofed_error_type_degrades(monkeypatch, spoof):
    class Spoof:
        @property
        def __class__(self):
            return spoof
    assert _on_done_logged(monkeypatch, _exc_with_name(Spoof())) == "Exception"


def test_on_done_honest_error_type_kept(monkeypatch):
    assert _on_done_logged(monkeypatch, ValueError("x")) == "ValueError"
