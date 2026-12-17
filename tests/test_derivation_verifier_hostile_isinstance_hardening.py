"""Hostile __class__ must abstain UNKNOWN, never escape verbatim.

2026-12-17 probe: claim/evidence/item with a __class__ property
raising RuntimeError/KeyboardInterrupt/SystemExit/custom
BaseException leaked the secret 12/12; a stateful __class__ flipping
str->int then escaped as TypeError from str.__len__.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.derivation_verifier import verify_with_derivation

SECRET = "SECRET_XYZ"
EXC = [RuntimeError, KeyboardInterrupt, SystemExit,
       type("CustomBoom", (BaseException,), {})]


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


@pytest.mark.parametrize("exc", EXC)
@pytest.mark.parametrize("where", ["claim", "evidence", "item"])
def test_hostile_class_abstains(exc, where):
    h = _hostile(exc)
    args = {"claim": (h, "Alpha is 2"),
            "evidence": ("Alpha is 2", h),
            "item": ("Alpha is 2", [h])}[where]
    assert verify_with_derivation(*args).status is AnswerStatus.UNKNOWN


class _Flip:
    def __init__(self, seq):
        self.seq = list(seq)

    @property
    def __class__(self):
        return self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]


@pytest.mark.parametrize("args", [
    (_Flip([str, int]), "Alpha is 2"),
    ("Alpha is 2", _Flip([list, str])),
    ("Alpha is 2", _Flip([str, list])),
    ("Alpha is 2", [_Flip([str, int])]),
])
def test_stateful_class_abstains(args):
    assert verify_with_derivation(*args).status is AnswerStatus.UNKNOWN


def test_honest_paths_unchanged():
    assert verify_with_derivation(
        "Alpha is 2", "Alpha is 2").status is AnswerStatus.CONFIRMED
    assert verify_with_derivation(
        "Alpha is 2", ["Alpha is 2"]).status is AnswerStatus.CONFIRMED
    assert verify_with_derivation(
        "Alpha is 3", "Alpha is 2").status is AnswerStatus.UNKNOWN
