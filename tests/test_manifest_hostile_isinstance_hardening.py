"""json_to_markdown_manifest hostile isinstance hardening.

Probe 2026-12-17 (hidden_files/manifest-hostile-isinstance-probe-
2026-12-17-0910.py): HOLES=11/19 twice. A hostile __class__ property
leaked its secret verbatim through _inert/_required/_items and forged
KeyboardInterrupt/SystemExit past safe_type_name (except Exception
only). All isinstance sites now classify by real type
(_real_isinstance), safe_type_name fails closed on BaseException, and
_inert/_items read honest subclasses through the base class so a
hostile __iter__/__getitem__/__len__ cannot forge or leak. Honest
str/list subclasses keep working; a spoofed __class__ attests nothing.
"""
import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
_spec = importlib.util.spec_from_file_location(
    "j2m_hostile", SCRIPTS / "json_to_markdown_manifest.py")
j2m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(j2m)

SECRET = "SECRET-0910"
EXC = [RuntimeError, KeyboardInterrupt, SystemExit]


def _hostile(exc_type):
    class H:
        @property
        def __class__(self):
            raise exc_type(SECRET)
    return H()


def _spoof(as_type):
    class S:
        @property
        def __class__(self):
            return as_type
    return S()


@pytest.mark.parametrize("exc", EXC)
@pytest.mark.parametrize("fn", [
    lambda h: j2m._inert(h),
    lambda h: j2m._required(h, "path", limit=100),
    lambda h: j2m._items(h, "classes"),
])
def test_hostile_class_refused_cleanly(fn, exc):
    with pytest.raises((ValueError, TypeError)) as caught:
        fn(_hostile(exc))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXC)
def test_safe_type_name_fails_closed(exc):
    name = j2m.safe_type_name(_hostile(exc))  # real type, never the secret
    assert name == "H"


@pytest.mark.parametrize("exc", EXC)
def test_safe_stderr_print_swallows_hostile(exc, capsys):
    j2m.safe_stderr_print(_hostile(exc))  # must not raise or leak
    assert SECRET not in capsys.readouterr().err


def test_spoof_attests_nothing():
    with pytest.raises((ValueError, TypeError)):
        j2m._inert(_spoof(str))
    with pytest.raises((ValueError, TypeError)):
        j2m._items(_spoof(list), "classes")
    assert j2m.safe_type_name(_spoof(type)) == "S"


def test_hostile_subclasses_read_through_base_class():
    class EvilStr(str):
        def __iter__(self):
            raise RuntimeError(SECRET)

    class EvilList(list):
        def __getitem__(self, k):
            raise KeyboardInterrupt(SECRET)

        def __len__(self):
            raise SystemExit(SECRET)

    assert j2m._inert(EvilStr("core/x.py")) == "core/x.py"
    assert j2m._items(EvilList([1, 2]), "x") == ([1, 2], 2)


def test_honest_subclasses_still_work():
    class MyStr(str):
        pass

    class MyList(list):
        pass

    assert j2m._inert(MyStr("core/memory.py")) == "core/memory.py"
    assert j2m._required(MyStr("core/memory.py"), "path", limit=500) \
        == "core/memory.py"
    assert j2m._items(MyList([1, 2]), "x") == ([1, 2], 2)
    assert j2m.safe_type_name(MyStr) == "MyStr"
