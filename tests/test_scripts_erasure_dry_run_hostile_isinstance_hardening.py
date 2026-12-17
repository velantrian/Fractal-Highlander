"""Hostile __class__ must not escape scripts/erasure_dry_run rendering.

2026-12-17 probe: 23/33 — core/erasure_dry_run was already fixed,
but its scripts mirror still used raw isinstance at 10 sites: a
__class__ property raising RuntimeError/KeyboardInterrupt/SystemExit
with a secret escaped _safe_jsonable/_inert/_get/render verbatim,
and __class__=str/dict/list/tuple spoofs crashed the unbound
base-class reads with raw TypeError. Fixed with _real_isinstance
(issubclass on the real type) at all 10 sites; honest subclasses
still pass and are read through the base class.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SECRET = "SECRET_XYZ"


def _load():
    name = "scripts_erasure_dry_run_hostile"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts/erasure_dry_run.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


m = _load()
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


def _spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls
    return S()


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_class_attests_only_type(exc):
    h = _hostile(exc)
    assert m._safe_jsonable(h).startswith("<")
    assert m._inert(h).startswith("<")
    assert m._get(h, "x") is None
    with pytest.raises(TypeError, match="report must be a dict"):
        m.render(h)


@pytest.mark.parametrize("cls", [str, dict, list, tuple])
def test_spoofed_class_attests_nothing(cls):
    s = _spoof(cls)
    assert m._safe_jsonable(s).startswith("<")
    assert m._inert(s).startswith("<")
    assert m._get(s, "x") is None


def test_hostile_and_spoofed_rows_inside_honest_report():
    out = m.render({"legacy_flagged_objects": _spoof(list),
                    "flagged_episodes": 3})
    assert "flagged episodes: 3" in out and "none" in out
    out = m.render({"legacy_flagged_objects": [_hostile(SystemExit)],
                    "flagged_episodes": 1})
    assert "flagged episodes: 1" in out and SECRET not in out
    assert m._safe_jsonable({_hostile(RuntimeError): 1, "a": 2}) == {"a": 2}


def test_honest_subclasses_and_render_preserved():
    class MyStr(str):
        pass

    class MyDict(dict):
        pass

    class MyList(list):
        pass

    assert m._inert(MyStr("hello")) == "hello"
    assert m._safe_jsonable(MyDict(a=1)) == {"a": 1}
    assert m._safe_jsonable(MyList([1, "x"])) == [1, "x"]
    out = m.render({"flagged_episodes": 5, "legacy_flagged_objects": [
        {"label": "L", "grp": "g", "n": 2}]})
    assert "flagged episodes: 5" in out and "L/g=2" in out
