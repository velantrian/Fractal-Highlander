"""Hardening: hostile __class__ vs config validators and secret_value.

Every isinstance gate in core/config.py (_clean_required, _reject_bool,
_stored_secret, _clean_secret, the effort/recall normalisers) consulted
__class__, so a hostile property raising KeyboardInterrupt/SystemExit/
custom BaseException escaped verbatim with its secret through every
settings entry point and secret_value(), and a __class__=str spoof hit
str.__str__ as raw TypeError (probe HOLES=48/68 x2, 2026-12-17).
Classification is by real type now; honest str/SecretStr subclasses
still pass and are read through the base class.
"""
import pytest
from pydantic import SecretStr, ValidationError

from core import config as C

SECRET = "hostile-probe-secret"
EXCS = [KeyboardInterrupt, SystemExit, RuntimeError]


class _Custom(BaseException):
    pass


EXCS.append(_Custom)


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


ENTRY_POINTS = [
    lambda v: C.DatabaseSettings(neo4j_user=v),
    lambda v: C.DatabaseSettings(neo4j_password=v),
    lambda v: C.DatabaseSettings(neo4j_uri=v),
    lambda v: C.LLMSettings(openai_api_key=v),
    lambda v: C.LLMSettings(openai_model=v),
    lambda v: C.LLMSettings(graphiti_openai_reasoning_effort=v),
    lambda v: C.MemorySettings(personal_group_id=v),
    lambda v: C.MemorySettings(recall_mode=v),
    lambda v: C.MemorySettings(recall_timeout_seconds=v),
    lambda v: C.CacheSettings(embedding_cache_max_size=v),
    lambda v: C.AppSettings(max_chat_turn_chars=v),
]


@pytest.mark.parametrize("exc", EXCS)
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_hostile_class_never_escapes_settings(entry, exc):
    with pytest.raises(ValidationError) as caught:
        entry(_hostile(exc))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_class_secret_value_is_empty(exc):
    assert C.secret_value(_hostile(exc)) == ""


@pytest.mark.parametrize("cls", [str, bool, SecretStr, int])
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_class_spoof_refused_cleanly(entry, cls):
    with pytest.raises(ValidationError):
        entry(_spoof(cls))


@pytest.mark.parametrize("cls", [str, bool, SecretStr, int])
def test_class_spoof_secret_value_is_empty(cls):
    assert C.secret_value(_spoof(cls)) == ""


def test_honest_subclasses_still_work():
    class MyStr(str):
        pass

    class MySecret(SecretStr):
        pass

    assert C.DatabaseSettings(neo4j_user=MyStr("velan")).neo4j_user == "velan"
    assert C.LLMSettings(
        graphiti_openai_reasoning_effort=MyStr("HIGH")
    ).graphiti_openai_reasoning_effort == "high"
    assert C.MemorySettings(recall_mode=MyStr("AUTO")).recall_mode == "auto"
    assert C.secret_value(MySecret("s3cret-value")) == "s3cret-value"
    assert C.secret_value(MyStr("plain-value")) == "plain-value"
    assert C.CacheSettings(embedding_cache_max_size=100).embedding_cache_max_size == 100
    with pytest.raises(ValidationError):
        C.CacheSettings(embedding_cache_max_size=True)
