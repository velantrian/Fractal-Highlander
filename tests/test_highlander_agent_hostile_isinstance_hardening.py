"""Hostile __class__ must not leak past highlander_agent (2026-12-17).

Probed HOLES=19/25: a hostile __class__ property raising
RuntimeError/KeyboardInterrupt/SystemExit/custom BaseException with a
secret escaped verbatim via raw isinstance in CostGuard.estimate_tokens,
HighlanderAgent._parse_date and the model raw/usage payload handling in
run(); __class__=str/dict spoofs crashed raw TypeError in base-class
reads. Classification is by real type now; honest subclasses still pass.
"""
from datetime import date

import pytest

from core.highlander_agent import CostGuard, HighlanderAgent, Source

SECRET = "SECRET-LEAK-0815"
SRC = [Source("S1", "The spring flows under the stone tower.")]
ANSWER = "The spring flows under the stone tower."


class _Boom(BaseException):
    pass


HOSTILE = [RuntimeError, KeyboardInterrupt, SystemExit, _Boom]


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


@pytest.mark.parametrize("exc_type", HOSTILE)
def test_estimate_tokens_hostile_class(exc_type):
    assert CostGuard.estimate_tokens(_hostile(exc_type)) == 0


@pytest.mark.parametrize("exc_type", HOSTILE)
def test_parse_date_hostile_class(exc_type):
    assert HighlanderAgent._parse_date(_hostile(exc_type)) is None


@pytest.mark.parametrize("exc_type", HOSTILE)
def test_model_raw_hostile_class(exc_type):
    agent = HighlanderAgent(lambda packet: _hostile(exc_type), SRC)
    assert agent.run("spring tower?").status == "unknown"


@pytest.mark.parametrize("exc_type", HOSTILE)
def test_model_usage_hostile_class(exc_type):
    agent = HighlanderAgent(
        lambda packet: {"text": ANSWER, "usage": _hostile(exc_type)}, SRC)
    assert agent.run("spring tower?").status == "verified"


def test_spoofs_attest_nothing():
    assert CostGuard.estimate_tokens(_spoof(str)) == 0
    assert HighlanderAgent._parse_date(_spoof(str)) is None
    assert HighlanderAgent._parse_date(_spoof(date)) is None
    agent = HighlanderAgent(lambda packet: _spoof(dict), SRC)
    assert agent.run("spring tower?").status == "unknown"
    agent = HighlanderAgent(
        lambda packet: {"text": ANSWER, "usage": _spoof(dict)}, SRC)
    assert agent.run("spring tower?").status == "verified"


def test_honest_subclasses_still_pass():
    class HonestStr(str):
        pass

    class HonestDict(dict):
        pass

    assert CostGuard.estimate_tokens(HonestStr("привет мир")) == 5
    assert CostGuard.estimate_tokens("hello world") == 3
    assert HighlanderAgent._parse_date("2026-12-17") is not None
    agent = HighlanderAgent(
        lambda packet: HonestDict(text=ANSWER,
                                  usage=HonestDict(input_tokens=5)), SRC)
    assert agent.run("spring tower?").status == "verified"
