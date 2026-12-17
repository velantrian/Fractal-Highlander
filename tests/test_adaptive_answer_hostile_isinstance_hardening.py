"""Hardening: hostile __class__ vs adaptive_answer isinstance gates.

isinstance in _plain_str, VerificationLedger.__init__ (max_entries)
and VerificationLedger.complete (verdict) consulted __class__, so a
hostile property raising KeyboardInterrupt/SystemExit/RuntimeError/
custom BaseException escaped verbatim with its secret through
classify/envelope/submit/evidence paths, and __class__=str/int spoofs
crashed raw with TypeError in str.encode / the bound comparison
(probe HOLES=29/44 x2, 2026-12-17). Classification is by real type
now; honest str/int subclasses still work, the stored cap is a plain
int, and an Enum with members cannot be subclassed.
"""
import pytest

from core.adaptive_answer import (
    AnswerEnvelope, AnswerStatus, Route, VerificationLedger,
    _plain_str, classify)

SECRET = "SECRET_ADAPTIVE_HOSTILE_ISINSTANCE"


class _Custom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, RuntimeError, _Custom]


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


def _spoof(cls):
    class S:
        __class__ = cls
    return S()


def _fresh():
    ledger = VerificationLedger()
    env = ledger.submit("hello answer", classify("hello", needs_provenance=True))
    return ledger, env


@pytest.mark.parametrize("exc", EXCS)
def test_plain_str_and_classify_hostile_refused_cleanly(exc):
    assert _plain_str(_hostile(exc)) is None
    with pytest.raises(ValueError) as caught:
        classify(_hostile(exc))
    assert SECRET not in str(caught.value)
    with pytest.raises(ValueError) as caught:
        AnswerEnvelope(text=_hostile(exc), route=Route.FAST)
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_ledger_max_entries_hostile_refused_cleanly(exc):
    with pytest.raises(ValueError) as caught:
        VerificationLedger(max_entries=_hostile(exc))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_complete_verdict_and_evidence_hostile_refused_cleanly(exc):
    ledger, env = _fresh()
    with pytest.raises(ValueError) as caught:
        ledger.complete(env.answer_id, version=env.version,
                        verdict=_hostile(exc), evidence=("proof text",))
    assert SECRET not in str(caught.value)
    ledger, env = _fresh()
    with pytest.raises(ValueError) as caught:
        ledger.complete(env.answer_id, version=env.version,
                        verdict=AnswerStatus.CONFIRMED,
                        evidence=(_hostile(exc),))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("cls", [str, int, bool, AnswerStatus])
def test_spoofs_are_not_what_they_claim(cls):
    assert _plain_str(_spoof(cls)) is None
    with pytest.raises(ValueError):
        classify(_spoof(cls))
    with pytest.raises(ValueError):
        VerificationLedger(max_entries=_spoof(cls))
    ledger, env = _fresh()
    with pytest.raises(ValueError):
        ledger.complete(env.answer_id, version=env.version,
                        verdict=_spoof(cls), evidence=("proof text",))


def test_honest_controls_unchanged():
    class HonestStr(str):
        pass

    class HonestInt(int):
        pass

    assert _plain_str(HonestStr("hi")) == "hi"
    assert classify(HonestStr("hello")).route is Route.FAST
    ledger = VerificationLedger(max_entries=HonestInt(5))
    assert type(ledger._max) is int and ledger._max == 5
    with pytest.raises(ValueError):
        VerificationLedger(max_entries=True)
    ledger, env = _fresh()
    out = ledger.complete(env.answer_id, version=env.version,
                          verdict=AnswerStatus.CONFIRMED,
                          evidence=(HonestStr("proof text"),))
    assert out.status is AnswerStatus.CONFIRMED
