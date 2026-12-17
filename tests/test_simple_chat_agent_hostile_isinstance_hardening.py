"""Hostile __class__ must not escape simple_chat_agent surfaces (2026-12-17).

isinstance() consults __class__: a property raising
KeyboardInterrupt/SystemExit/custom BaseException escaped verbatim with
its secret from _clean_episode_uuid/_document_outcome/_episode_uuid/
answer_core/_generate_chat_summary (probe 27/27), and __class__ spoofs
crashed the base-class reads. Classification is by real type now;
honest subclasses still pass and are read via the base class.
"""
import asyncio

import pytest

import simple_chat_agent as sca

SECRET = "SECRET-LEAK-0850"


class _Forged(BaseException):
    pass


def _hostile(exc_type=_Forged):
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


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt, SystemExit, _Forged])
def test_clean_episode_uuid_hostile_class_refused_cleanly(exc_type):
    assert sca._clean_episode_uuid(_hostile(exc_type)) is None


def test_clean_episode_uuid_spoof_and_lying_subclass():
    assert sca._clean_episode_uuid(_spoof(str)) is None

    class LyingStr(str):
        def __iter__(self):
            return iter("mallory-uuid")

        def strip(self, *args):
            return "mallory-uuid"

    assert sca._clean_episode_uuid(LyingStr("real-uuid-1")) == "real-uuid-1"
    assert sca._clean_episode_uuid("real-uuid-1") == "real-uuid-1"


@pytest.mark.parametrize("exc_type", [RuntimeError, KeyboardInterrupt, SystemExit, _Forged])
def test_document_outcome_hostile_class_unknown(exc_type):
    out = sca._document_outcome(_hostile(exc_type))
    assert out["status"] == sca.PERSIST_UNKNOWN
    assert SECRET not in str(out)


def test_document_outcome_spoofs_and_stored_hooks():
    assert sca._document_outcome(_spoof(dict))["status"] == sca.PERSIST_UNKNOWN
    out = sca._document_outcome({"completeness": "partial", "chunks": _hostile(),
                                 "warnings": [_hostile(), _spoof(str)]})
    assert out["status"] == sca.PERSIST_PARTIAL
    assert out["chunks"] == {}
    assert SECRET not in str(out)

    class HostileHash:
        def __hash__(self):
            raise _Forged(SECRET)

        def __eq__(self, other):
            raise _Forged(SECRET)

    out = sca._document_outcome({"completeness": HostileHash(), "status": HostileHash()})
    assert out["status"] == sca.PERSIST_UNKNOWN

    class LyingDict(dict):
        def get(self, key, default=None):
            return "complete"

    assert sca._document_outcome(
        LyingDict(completeness="partial"))["status"] == sca.PERSIST_PARTIAL


def test_episode_uuid_hostile_and_spoof():
    assert sca._episode_uuid(_hostile()) is None
    assert sca._episode_uuid(_spoof(dict)) is None

    class HostileProp:
        @property
        def episode(self):
            raise _Forged(SECRET)

    assert sca._episode_uuid(HostileProp()) is None
    assert sca._episode_uuid({"uuid": "ep-1"}) == "ep-1"


def test_answer_core_hostile_message_is_empty_fallback():
    agent = sca.SimpleChatAgent(None, None)
    for bad in (_hostile(), _spoof(str)):
        reply, _, ctx = asyncio.run(agent.answer_core(bad))
        assert "Пустое сообщение" in reply
        assert ctx is None


def test_generate_summary_hostile_turns_refused_cleanly():
    for bad in (_hostile(), _spoof(list), [_hostile()],
                [{"content": _hostile()}], [{"content": _spoof(str)}]):
        with pytest.raises(ValueError) as err:
            asyncio.run(sca._generate_chat_summary(bad))
        assert SECRET not in str(err.value)
