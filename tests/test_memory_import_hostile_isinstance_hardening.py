"""Hostile ``__class__`` must not leak or spoof through memory import.

Classification is by real type (``issubclass(type(x), ...)``): a raising
``__class__`` property previously escaped verbatim (secret included) from
every raw ``isinstance`` site in memory_import, and ``__class__`` spoofs
(str/list/dict) crashed base-class reads with raw TypeError/AttributeError.
Honest subclasses still pass and are read via the base class.
"""

import asyncio
from pathlib import Path

import pytest

from core.memory_import import (
    _dict_get,
    _extract_json_text,
    apply_import_plan,
    build_import_plan,
)

SECRET = "SECRET-0820"


class _Boom(BaseException):
    pass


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


_EXC = [RuntimeError, KeyboardInterrupt, SystemExit, _Boom]


@pytest.mark.parametrize("exc", _EXC)
def test_hostile_class_never_leaks(exc):
    assert _dict_get(_hostile(exc), "added") is None
    assert _extract_json_text(_hostile(exc)) == []
    with pytest.raises(ValueError, match="import path"):
        build_import_plan(_hostile(exc))
    with pytest.raises(ValueError, match="import plan must be a dict"):
        asyncio.run(apply_import_plan(None, _hostile(exc)))
    with pytest.raises(ValueError, match="apply must be"):
        asyncio.run(apply_import_plan(None, {}, apply=_hostile(exc)))


@pytest.mark.parametrize("cls", [str, list, dict, Path, bool])
def test_spoofed_class_is_honestly_not_that_type(cls):
    assert _dict_get(_spoof(cls), "added") is None
    assert _extract_json_text(_spoof(cls)) == []
    with pytest.raises(ValueError, match="import path"):
        build_import_plan(_spoof(cls))
    with pytest.raises(ValueError, match="import plan must be a dict"):
        asyncio.run(apply_import_plan(None, _spoof(cls)))


def test_spoofed_bool_apply_flag_refused():
    with pytest.raises(ValueError, match="apply must be"):
        asyncio.run(apply_import_plan(None, {}, apply=_spoof(bool)))


def test_honest_subclasses_still_read_via_base_class(tmp_path):
    class S(str):
        def strip(self, *a):  # lying override must not steer extraction
            return "forged"

    class L(list):
        def __iter__(self):
            return iter(["forged"])

    class D(dict):
        def items(self):
            return [("content", "forged")]

        def __contains__(self, key):
            return False

    assert _extract_json_text(S("  real note  ")) == ["real note"]
    assert _extract_json_text(L(["real note"])) == ["real note"]
    assert _extract_json_text(D(content="real note")) == ["real note"]
    assert _dict_get(D(added=3), "added") == 3

    path = tmp_path / "memory.md"
    path.write_text("Important external note", encoding="utf-8")
    plan = build_import_plan(S(str(path)), source_type="openclaw")
    assert plan["mode"] == "PREVIEW"
    assert plan["entry_count"] == 1
