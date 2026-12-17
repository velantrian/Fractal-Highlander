"""Hostile ``__class__`` must not leak or spoof through the SQLite ledger.

Classification is by real type (``issubclass(type(x), ...)``): a raising
``__class__`` property previously escaped verbatim (secret included) from
every raw ``isinstance`` site in sqlite_meta, a ``__class__=str/int`` spoof
crashed base reads with raw TypeError, and a ``__class__=Path`` spoof was
accepted -- minting a ledger file named by the object's repr. Honest
subclasses still pass and are read via the base class.
"""

from pathlib import Path

import pytest

from fractal_lab.backends.sqlite_meta import SqliteLabMeta, _clean_label

SECRET = "SECRET-XYZ"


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
def test_hostile_class_never_leaks(exc, tmp_path):
    with SqliteLabMeta(tmp_path / "m.db") as meta:
        calls = [
            lambda: _clean_label(_hostile(exc), "backend"),
            lambda: SqliteLabMeta(_hostile(exc)),
            lambda: meta.record_run("sqlite", "ok", _hostile(exc)),
            lambda: meta.list_runs(_hostile(exc)),
        ]
        for call in calls:
            with pytest.raises(ValueError) as caught:
                call()
            assert SECRET not in str(caught.value)


@pytest.mark.parametrize("cls", [str, int, bool, Path])
def test_spoofed_class_refused(cls, tmp_path):
    with SqliteLabMeta(tmp_path / "m.db") as meta:
        calls = [
            lambda: _clean_label(_spoof(cls), "backend"),
            lambda: SqliteLabMeta(_spoof(cls)),
            lambda: meta.record_run("sqlite", "ok", _spoof(cls)),
            lambda: meta.list_runs(_spoof(cls)),
        ]
        for call in calls:
            with pytest.raises(ValueError):
                call()


def test_honest_subclasses_still_work(tmp_path):
    class S(str):
        pass

    class I(int):
        pass

    assert _clean_label(S("sqlite"), "backend") == "sqlite"
    with SqliteLabMeta(tmp_path / "m.db") as meta:
        meta.record_run(S("sqlite"), S("ok"), S("note"))
        assert len(meta.list_runs(I(5))) == 1


def test_lying_int_subclass_cannot_widen_limit(tmp_path):
    class LyingInt(int):
        def __le__(self, other):
            return True

        __ge__ = __le__

    with SqliteLabMeta(tmp_path / "m.db") as meta:
        with pytest.raises(ValueError):
            meta.list_runs(LyingInt(10**9))
