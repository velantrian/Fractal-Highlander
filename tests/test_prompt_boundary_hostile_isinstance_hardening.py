"""Hardening: hostile __class__ vs prompt_boundary classification gates.

Every isinstance site in core/prompt_boundary consulted __class__: a
hostile property raising KeyboardInterrupt/SystemExit/custom
BaseException escaped this last boundary before the provider verbatim
with its secret via user_message, memory_text, the summary transcript
and payload value/nested/item/key (probe HOLES=28/46, 2026-12-17).
Classification is by real type now; honest subclasses still pass and
are read through the base class, forged __class__ spoofs attest
nothing and are refused cleanly.
"""
import pytest

from core.prompt_boundary import (
    build_memory_user_content,
    build_summary_user_content,
    serialize_prompt_payload,
)

SECRET = "SECRET-LEAK-0800"


class _Custom(BaseException):
    pass


EXCS = [RuntimeError, KeyboardInterrupt, SystemExit, _Custom]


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


def _entries(value):
    return [
        lambda: build_memory_user_content(value),
        lambda: build_memory_user_content("hello world", value),
        lambda: build_summary_user_content(value),
        lambda: serialize_prompt_payload(value),
        lambda: serialize_prompt_payload({"a": value}),
        lambda: serialize_prompt_payload([value]),
        lambda: serialize_prompt_payload({value: 1}),
    ]


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_class_never_escapes(exc):
    for entry in _entries(_hostile(exc)):
        with pytest.raises((TypeError, ValueError)) as caught:
            entry()
        assert SECRET not in str(caught.value)


@pytest.mark.parametrize("cls", [str, bool, int, float, dict, list, tuple])
def test_spoofed_class_attests_nothing(cls):
    for entry in _entries(_spoof(cls)):
        with pytest.raises((TypeError, ValueError)) as caught:
            entry()
        assert SECRET not in str(caught.value)


def test_honest_subclasses_still_pass():
    class S(str):
        pass

    class D(dict):
        pass

    class L(list):
        pass

    class I(int):
        pass

    class F(float):
        pass

    assert serialize_prompt_payload(S("hello")) == '"hello"'
    assert serialize_prompt_payload(D(a=1)) == '{"a":1}'
    assert serialize_prompt_payload(L([1, S("x")])) == '[1,"x"]'
    assert serialize_prompt_payload(I(7)) == "7"
    assert serialize_prompt_payload(F(1.5)) == "1.5"
    assert serialize_prompt_payload(True) == "true"
    assert "hello world" in build_memory_user_content(
        S("hello world"), S("memory text here"))
    assert "transcript text" in build_summary_user_content(
        S("transcript text"))
