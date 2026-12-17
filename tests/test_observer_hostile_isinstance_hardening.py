"""Hostile __class__ must not escape Observer/StageLog verbatim.

isinstance consults __class__; a property raising
KeyboardInterrupt/SystemExit/custom BaseException leaked its secret
message through every StageEntry field and StageLog.get/dependents
(2026-12-17 probe HOLES=48/59).  Root was raw isinstance in
core/observer.py helpers (_plain_uncached, _plain_id_uncached,
_plain_tuple, render over-budget check) plus refutes in
core/observer_stage_log.py.  A stateful __class__ (str, then int)
also made str.__len__ raise raw TypeError.
"""
import pytest

from core.observer import _plain, _plain_id, _plain_tuple, _plain_visible
from core.observer_stage_log import StageEntry, StageLog

SECRET = "SECRET-XYZ"
BASE = dict(stage_id="s1", stage="Verify", topic="licensing",
            claim="c", check="k", verdict="open", decision="d",
            falsifier="f")


def _hostile(exc_type):
    class H:
        @property
        def __class__(self):
            raise exc_type(SECRET)
    return H()


class _Flip:
    def __init__(self):
        self.n = 0

    @property
    def __class__(self):
        self.n += 1
        return str if self.n == 1 else int


EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]
FIELDS = ["stage_id", "stage", "topic", "claim", "verdict", "decision",
          "falsifier", "hypothesis", "evidence", "dependencies",
          "direction", "refutes"]


@pytest.mark.parametrize("exc", EXCS)
@pytest.mark.parametrize("field", FIELDS)
def test_stage_entry_hostile_field_refused_cleanly(exc, field):
    kw = dict(BASE, **{field: _hostile(exc)})
    with pytest.raises(ValueError) as err:
        StageEntry(**kw)
    assert SECRET not in str(err.value)


@pytest.mark.parametrize("exc", EXCS)
def test_observer_helpers_hostile_refused_cleanly(exc):
    for fn in (lambda v: _plain(v), _plain_visible, _plain_id,
               _plain_tuple):
        with pytest.raises(ValueError) as err:
            fn(_hostile(exc))
        assert SECRET not in str(err.value)


@pytest.mark.parametrize("exc", EXCS)
def test_stage_log_lookup_hostile_refused_cleanly(exc):
    log = StageLog()
    for fn in (log.get, log.dependents):
        with pytest.raises(ValueError) as err:
            fn(_hostile(exc))
        assert SECRET not in str(err.value)


@pytest.mark.parametrize("field", ["refutes", "stage", "verdict",
                                   "evidence", "dependencies"])
def test_stateful_class_flip_refused_cleanly(field):
    kw = dict(BASE, **{field: _Flip()})
    with pytest.raises(ValueError):
        StageEntry(**kw)


def test_honest_paths_unchanged():
    entry = StageEntry(**dict(BASE, evidence=["doc-1"],
                              verdict="supported", direction="committed"))
    log = StageLog()
    log.append(entry)
    assert log.get("s1") is not None
    assert log.standing_ids() == ("s1",)
    # str subclass with honest content still accepted, stored plain
    class Sub(str):
        pass
    assert StageEntry(**dict(BASE, stage_id=Sub("s2"))).stage_id == "s2"
    assert _plain_tuple([Sub("a")]) == ("a",)
