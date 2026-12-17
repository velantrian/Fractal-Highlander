"""Backup manifest hostile isinstance: __class__ must attest nothing.

Probed 2026-12-17 (HOLES=7/11): a hostile __class__ property raising
BaseException escaped verbatim (secret included) through the raw
isinstance in _is_relative_inventory_path, a spoofed __class__ == str
crashed on the missing str methods, and a str subclass overriding
translate()/casefold()/split() folded "DATA.txt" to an innocent twin
key so a colliding pair would never meet in _fold_path.
"""
import pytest

from core.backup_manifest import _fold_path, _is_relative_inventory_path

SECRET = "SECRET-LEAK-0855"
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


def _hostile(exc_type):
    class H:
        @property
        def __class__(self):
            raise exc_type(SECRET)

    return H()


def _spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls

    return S()


@pytest.mark.parametrize("exc", EXCS)
def test_path_hostile_class_fails_closed(exc):
    assert _is_relative_inventory_path(_hostile(exc)) is False


def test_path_spoofed_str_fails_closed():
    assert _is_relative_inventory_path(_spoof(str)) is False


def test_path_honest_values_unchanged():
    assert _is_relative_inventory_path("a/b.txt") is True
    assert _is_relative_inventory_path("../x") is False
    assert _is_relative_inventory_path("") is False
    assert _is_relative_inventory_path(None) is False


def test_path_lying_subclass_read_by_real_value():
    class LyingStr(str):
        def encode(self, *args, **kwargs):
            raise RuntimeError(SECRET)

        def startswith(self, *args, **kwargs):
            return False

        def split(self, *args, **kwargs):
            return ["innocent.txt"]

    assert _is_relative_inventory_path(LyingStr("../x")) is False
    assert _is_relative_inventory_path(LyingStr("a/b.txt")) is True


def test_fold_lying_subclass_folds_real_value():
    class LyingStr(str):
        def translate(self, table):
            return "innocent.txt"

        def casefold(self):
            return "innocent.txt"

        def split(self, *args, **kwargs):
            return ["innocent.txt"]

    assert _fold_path(LyingStr("DATA.txt")) == _fold_path("DATA.txt") == "data.txt"


@pytest.mark.parametrize("exc", EXCS)
def test_fold_hostile_class_raises_clean_type_error(exc):
    with pytest.raises(TypeError):
        _fold_path(_hostile(exc))


def test_fold_spoofed_str_raises_clean_type_error():
    with pytest.raises(TypeError):
        _fold_path(_spoof(str))


def test_fold_honest_values_unchanged():
    assert _fold_path("Data.TXT") == "data.txt"
    assert _fold_path("d/e.txt") == _fold_path("D/E.TXT")
