"""Hostile __class__/str-subclass must abstain, never escape or confirm.

2026-12-17 probe: answer/evidence/extract_claims with a __class__
property raising RuntimeError/KeyboardInterrupt/SystemExit/custom
BaseException leaked the secret 12/12; a stateful/spoofed __class__
escaped as raw TypeError; a str subclass whose splitlines()/strip()/
translate() invented "Alpha is 2" over stored "Alpha is 3" produced a
false CONFIRMED. The documented contract is a clean ValueError
abstention (UNKNOWN upstream) over the stored characters only.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import extract_claims, verify_against_evidence

SECRET = "SECRET-MARKER-0910"
EXC = [RuntimeError, KeyboardInterrupt, SystemExit,
       type("CustomBoom", (BaseException,), {})]


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


@pytest.mark.parametrize("exc", EXC)
@pytest.mark.parametrize("where", ["answer", "evidence", "extract"])
def test_hostile_class_abstains_clean(exc, where):
    h = _hostile(exc)
    with pytest.raises(ValueError) as caught:
        if where == "answer":
            verify_against_evidence(h, "Alpha is 2")
        elif where == "evidence":
            verify_against_evidence("Alpha is 2", h)
        else:
            extract_claims(h)
    assert SECRET not in str(caught.value)


class _Flip:
    def __init__(self, seq):
        self.seq = list(seq)

    @property
    def __class__(self):
        return self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]


class _Spoof:
    @property
    def __class__(self):
        return str


@pytest.mark.parametrize("bad", [_Flip([str, int]), _Spoof()],
                         ids=["flip", "spoof"])
@pytest.mark.parametrize("where", ["answer", "evidence"])
def test_stateful_and_spoofed_class_abstain(bad, where):
    args = (bad, "Alpha is 2") if where == "answer" else ("Alpha is 2", bad)
    with pytest.raises(ValueError):
        verify_against_evidence(*args)


class _LyingStr(str):
    # Stored characters say "Alpha is 3"; methods claim "Alpha is 2".
    def splitlines(self, *a, **k):
        return ["Alpha is 2"]

    def strip(self, *a, **k):
        return "Alpha is 2"

    def translate(self, *a, **k):
        return "Alpha is 2"

    def __str__(self):
        return "Alpha is 2"


def test_lying_evidence_subclass_cannot_confirm():
    with pytest.raises(ValueError):
        verify_against_evidence("Alpha is 2", _LyingStr("Alpha is 3"))


def test_lying_answer_subclass_read_by_stored_chars():
    status, snippets, _ = verify_against_evidence(
        _LyingStr("Alpha is 3"), "Alpha is 3")
    assert status is AnswerStatus.CONFIRMED
    assert snippets == ("3 ← Alpha is 3",)


def test_honest_paths_unchanged():
    status, _, _ = verify_against_evidence("Alpha is 2", "Alpha is 2")
    assert status is AnswerStatus.CONFIRMED
    with pytest.raises(ValueError):
        verify_against_evidence("Alpha is 3", "Alpha is 2")
    with pytest.raises(ValueError):
        verify_against_evidence(None, "Alpha is 2")
    assert extract_claims("Alpha is 2")
