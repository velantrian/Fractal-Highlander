"""Embeddings claim-object isinstance: the claim must not be consulted.

Probed 2026-12-17 (HOLES=4/9): _normalise read text.__class__ guarded,
but isinstance(claimed, type) then consulted the claim object's own
__class__, which raised RuntimeError/KeyboardInterrupt/SystemExit/custom
BaseException with a secret verbatim. Fixed by classifying the claim by
real type; a spoofed str claim keeps its ValueError, honest str and
subclasses are unchanged. The remaining raw isinstance sites in
embeddings.py read json.load plain types only.
"""
import pytest

from core import embeddings as emb

SECRET = "SECRET_XYZ"


class Boom(BaseException):
    pass


@pytest.mark.parametrize(
    "exc", [RuntimeError, KeyboardInterrupt, SystemExit, Boom])
def test_evil_claim_object_refused_cleanly(exc):
    class EvilClaim:
        @property
        def __class__(self):
            raise exc(SECRET)

    class Text:
        @property
        def __class__(self):
            return EvilClaim()

    with pytest.raises(TypeError) as caught:
        emb._normalise(Text())
    assert SECRET not in str(caught.value)


def test_spoofed_str_claim_keeps_value_error():
    class Text:
        @property
        def __class__(self):
            return str

    with pytest.raises(ValueError):
        emb._normalise(Text())


def test_metaclass_str_claim_keeps_value_error():
    class Meta(type):
        @property
        def __class__(cls):
            raise SystemExit(SECRET)

    class ClaimedStr(str, metaclass=Meta):
        pass

    class Text:
        @property
        def __class__(self):
            return ClaimedStr

    with pytest.raises(ValueError) as caught:
        emb._normalise(Text())
    assert SECRET not in str(caught.value)


def test_honest_text_unchanged():
    assert emb._normalise("  hello world  ") == "hello world"


def test_honest_subclass_unchanged():
    class HonestStr(str):
        pass

    assert emb._normalise(HonestStr("  hello world  ")) == "hello world"
