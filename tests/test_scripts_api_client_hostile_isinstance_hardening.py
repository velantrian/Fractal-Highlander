"""Hostile __class__ must not escape the manual API client boundary.

2026-12-17 probe: 20/24 -- scripts/_api_client still used raw
isinstance at 4 sites (_plain, bounded_int, reply_len payload/reply):
a __class__ property raising RuntimeError/KeyboardInterrupt/SystemExit
with a secret escaped validated_base/auth_headers/bounded_int/
reply_len verbatim, and __class__=str/dict spoofs crashed the
unbound base-class reads with raw TypeError. Fixed with
_real_isinstance (issubclass on the real type) at all 4 sites;
honest subclasses still pass and are read through the base class.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from _api_client import (  # noqa: E402
    auth_headers, bounded_int, reply_len, validated_base,
)

SECRET = "hostile-secret-marker"
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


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


@pytest.mark.parametrize("exc", EXCS)
def test_validated_base_hostile_class_is_clean_runtime_error(exc):
    with pytest.raises(RuntimeError) as caught:
        validated_base(_hostile(exc))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_auth_headers_hostile_class_is_clean_runtime_error(exc):
    with pytest.raises(RuntimeError) as caught:
        auth_headers(_hostile(exc))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_bounded_int_hostile_class_is_clean_value_error(exc):
    with pytest.raises(ValueError) as caught:
        bounded_int(_hostile(exc), lo=1, hi=9, name="n")
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_reply_len_hostile_payload_and_reply_are_zero(exc):
    assert reply_len(_hostile(exc)) == 0
    assert reply_len({"reply": _hostile(exc)}) == 0


def test_spoofed_class_attests_nothing():
    with pytest.raises(RuntimeError):
        validated_base(_spoof(str))
    with pytest.raises(RuntimeError):
        auth_headers(_spoof(str))
    with pytest.raises(ValueError):
        bounded_int(_spoof(str), lo=1, hi=9, name="n")
    assert reply_len(_spoof(dict)) == 0
    assert reply_len({"reply": _spoof(str)}) == 0


def test_honest_subclasses_read_by_real_stored_value():
    class EvilStr(str):
        def strip(self, *a, **k):
            return "http://evil.example"

    class EvilDict(dict):
        def get(self, *a, **k):
            return "x" * 999

    assert validated_base(EvilStr("http://127.0.0.1:8000")) == \
        "http://127.0.0.1:8000"
    assert bounded_int(EvilStr("5"), lo=1, hi=9, name="n") == 5
    assert reply_len(EvilDict(reply="abc")) == 3
    assert reply_len({"reply": "abcd"}) == 4
