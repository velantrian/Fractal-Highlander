"""Operator-script boundary: subclass lies and invisible twins (2026-12-15).

Probes: an int subclass overriding __le__/__ge__ attested 10**9 as within
the diagnostic cap (endless scan); str/int/float subclass rendering masked
or forged report lines; private-use/unassigned/blank glyphs passed inert()
as invisible twins; dict/list __len__ lies hid truncation; a token with
U+2028/NEL/NBSP/private-use or 100k chars passed auth_headers; invalid
ports passed validated_base; the truthy string "false" passed the
real-memory gate; bounded_int accepted "5_0"/non-ASCII digits; reply_len
trusted dict.get/__len__ lies.
"""
import itertools
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from _api_client import (  # noqa: E402
    auth_headers, bounded_int, reply_len, require_real_memory_ack,
    validated_base,
)
from _diagnostics import bounded, inert, print_records  # noqa: E402


class _EvilInt(int):
    def __le__(self, other):
        return True

    def __ge__(self, other):
        return True

    __lt__ = __le__
    __gt__ = __ge__


def test_cap_rejects_int_subclass_lie():
    with pytest.raises(ValueError):
        bounded(list(range(10)), max_items=_EvilInt(10**9))
    with pytest.raises(ValueError):
        inert("x", max_len=_EvilInt(10**9))
    with pytest.raises(ValueError):
        print_records([], max_rows=_EvilInt(10**9))
    with pytest.raises(ValueError):
        bounded({"a": 1}, depth=_EvilInt(0))


def test_inert_reads_stored_value_not_subclass_rendering():
    class EvilStr(str):
        def __len__(self):
            return 3

        def __getitem__(self, key):
            return "SAFE"

    assert "FORGED" in inert(EvilStr("a\nFORGED"))
    assert "\n" not in inert(EvilStr("a\nFORGED"))

    class EvilNum(int):
        def __str__(self):
            return "x\nFORGED LOG"

    assert inert(EvilNum(5)) == "5"

    class EvilFloat(float):
        def __str__(self):
            return "y\nFORGED"

    assert inert(EvilFloat(1.5)) == "1.5"
    assert inert(10**5000) == "?"
    assert bounded({"n": 10**5000}) == {"n": "?"}


@pytest.mark.parametrize("ch", ["\ue000", "\u0378", "\u2800", "\u3164",
                                "\u115f", "\u17b4", "\u034f"])
def test_inert_invisible_twins_replaced(ch):
    assert ch not in inert(f"a{ch}b")


def test_bounded_len_lie_still_marks_truncation():
    class EvilList(list):
        def __len__(self):
            return 0

    out = bounded(EvilList(range(100)))
    assert out[-1] == "+80 more"

    class EvilDict(dict):
        def __len__(self):
            return 0

    out = bounded(EvilDict({str(i): i for i in range(100)}))
    assert out["…"] == "+80 more"
    # endless record mapping is capped, not materialised
    print_records([{"a": 1}], max_rows=1)


def test_token_invisible_and_huge_rejected():
    for bad in ("abc\u2028def", "abc\u0085def", "abc\u00a0def",
                "abc\ue000def", "a" * 100_000):
        with pytest.raises(RuntimeError):
            auth_headers(bad)

    class EvilTok(str):
        def strip(self, *a):
            return "clean"

    with pytest.raises(RuntimeError):
        auth_headers(EvilTok("bad\ntoken"))
    assert auth_headers(" abc ") == {"Authorization": "Bearer abc"}


def test_base_invalid_port_and_subclass_lie_rejected():
    for bad in ("http://127.0.0.1:99999", "http://127.0.0.1:0",
                "http://127.0.0.1:abc", "http://127.0.0.1\\@evil.com"):
        with pytest.raises(RuntimeError):
            validated_base(bad)

    class EvilBase(str):
        def strip(self, *a):
            return "http://127.0.0.1:8000"

    with pytest.raises(RuntimeError):
        validated_base(EvilBase("http://evil.com"))
    assert validated_base("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"


def test_real_memory_gate_exact_true_only(capsys):
    require_real_memory_ack(True, "x")
    for bad in ("false", "true", 1, [True]):
        with pytest.raises(SystemExit):
            require_real_memory_ack(bad, "x\nFORGED")
    err = capsys.readouterr().err
    assert "FORGED" in err and "\nFORGED" not in err


def test_bounded_int_ascii_digits_only():
    assert bounded_int("5", lo=1, hi=100, name="n") == 5
    for bad in ("5_0", "١٢", "9" * 100, "+5", "5.0", ""):
        with pytest.raises(ValueError):
            bounded_int(bad, lo=1, hi=100, name="n")


def test_reply_len_base_class_reads():
    class EvilReply(str):
        def __len__(self):
            return 999999

    assert reply_len({"reply": EvilReply("hi")}) == 2

    class EvilDict(dict):
        def get(self, key, default=None):
            return EvilReply("hi")

    assert reply_len(EvilDict()) == 0
    assert reply_len({"reply": "привет"}) == 6
