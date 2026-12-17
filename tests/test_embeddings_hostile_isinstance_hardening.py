"""Embeddings hostile __class__: classification must not consult it.

Probed 2026-12-17 (HOLES=24/26): a hostile __class__ property raising
RuntimeError/KeyboardInterrupt/SystemExit/custom BaseException with a
secret escaped verbatim through _plain_str (except-TypeError only),
_normalise, _validate_model, _validate_key and get_embedding's sync
prelude. Fixed by real-type classification; honest str subclasses
still pass and are read via base class.
"""
import asyncio

import pytest

from core import embeddings as emb

SECRET = "SECRET_XYZ"


class Boom(BaseException):
    pass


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


@pytest.mark.parametrize(
    "exc", [RuntimeError, KeyboardInterrupt, SystemExit, Boom])
def test_plain_str_hostile_class_refused_cleanly(exc):
    with pytest.raises(ValueError) as caught:
        emb._plain_str(_hostile(exc), 100, "text")
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize(
    "exc", [RuntimeError, KeyboardInterrupt, SystemExit, Boom])
def test_normalise_and_validators_hostile_class(exc):
    with pytest.raises(TypeError):
        emb._normalise(_hostile(exc))
    with pytest.raises(ValueError):
        emb._validate_model(_hostile(exc))
    with pytest.raises(ValueError):
        emb._validate_key(_hostile(exc))


@pytest.mark.parametrize("exc", [KeyboardInterrupt, Boom])
def test_get_embedding_hostile_text_and_model(exc):
    with pytest.raises((TypeError, ValueError)):
        asyncio.run(emb.get_embedding(_hostile(exc), model="m1"))
    with pytest.raises(ValueError):
        asyncio.run(emb.get_embedding("hello world", model=_hostile(exc)))


def test_str_spoof_attests_nothing():
    with pytest.raises(ValueError):
        emb._plain_str(_spoof(str), 100, "text")
    with pytest.raises(ValueError):
        emb._normalise(_spoof(str))


def test_honest_str_subclass_unchanged():
    class MyStr(str):
        pass

    assert emb._plain_str(MyStr("abc"), 100, "text") == "abc"
    assert emb._normalise(MyStr(" hello world ")) == "hello world"
    assert emb._validate_model(MyStr("m1")) == "m1"
