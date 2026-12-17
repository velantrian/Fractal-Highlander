"""scripts/_diagnostics vs hostile/spoofed __class__ (2026-12-17).

Raw isinstance consulted __class__: a raising property escaped
RuntimeError/KeyboardInterrupt/SystemExit with its secret message out
of inert/bounded/bounded_rows/print_records, spoofed
__class__=str/dict/list/int crashed unbound base reads with raw
TypeError, and a spoofed claim + inventing __iter__ attested forged
diagnostic rows (probe HOLES=24/30). Classification is now by real
type; honest subclasses/generators are unchanged.
"""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from _diagnostics import bounded, bounded_rows, inert, print_records  # noqa: E402

SECRET = "SECRET_XYZ"


def hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


def spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls

        def __iter__(self):
            return iter([{"forged": 1}])
    return S()


@pytest.mark.parametrize("exc", [RuntimeError, KeyboardInterrupt, SystemExit])
def test_hostile_class_never_escapes(exc, capsys):
    assert SECRET not in inert(hostile(exc))
    assert SECRET not in repr(bounded(hostile(exc)))
    assert bounded_rows(hostile(exc), 5) == ([], False)
    with pytest.raises(TypeError) as caught:
        print_records(hostile(exc))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("cls", [str, dict, list, tuple, set, int, float, bool])
def test_spoofed_class_attests_nothing(cls):
    assert SECRET not in inert(spoof(cls))
    assert "forged" not in repr(bounded(spoof(cls)))


def test_spoofed_claim_inventing_stream_refused(capsys):
    assert bounded_rows(spoof(int), 5) == ([], False)
    with pytest.raises(TypeError):
        print_records(spoof(int))
    assert "forged" not in capsys.readouterr().out


def test_honest_subclasses_and_generators_unchanged(capsys):
    class MyStr(str):
        pass

    class MyDict(dict):
        pass

    class MyList(list):
        pass

    assert inert(MyStr("hello")) == "hello"
    assert bounded(MyDict(a=1)) == {"a": 1}
    assert bounded(MyList([1, 2])) == [1, 2]
    assert bounded_rows(MyList([1, 2, 3]), 2) == ([1, 2], True)
    assert bounded_rows(iter([1, 2]), 5) == ([1, 2], False)
    print_records([{"a": 1}])
    assert "a" in capsys.readouterr().out
