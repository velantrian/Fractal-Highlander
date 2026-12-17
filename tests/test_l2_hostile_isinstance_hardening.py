"""Hostile __class__ must not escape or attest via L2 semantic surfaces.

2026-12-17 probe: 23/41 holes -- a __class__ property raising
BaseException+secret escaped verbatim through raw isinstance in
_plain_capped/_render_source/_normalize_allowed_groups/records/member/
item, and spoofed __class__ == str crashed base-class reads.
Fix: _real_isinstance classifies by real type only.
"""
import asyncio
from types import SimpleNamespace

import pytest

from layers import l2_semantic as m

SECRET = "SECRET_L2"


class Boom(BaseException):
    pass


def hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc

    return H()


def spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls

    return S()


EXCS = [RuntimeError(SECRET), KeyboardInterrupt(SECRET),
        SystemExit(SECRET), Boom(SECRET)]


@pytest.mark.parametrize("exc", EXCS)
def test_plain_and_render_fail_closed(exc):
    assert m._plain_capped(hostile(exc), 100) is None
    assert m._render_source(hostile(exc)) == ""
    with pytest.raises(ValueError):
        m._clean_entity_name(hostile(exc))


@pytest.mark.parametrize("exc", EXCS)
def test_normalize_hostile_no_secret(exc):
    with pytest.raises((TypeError, ValueError)) as ei:
        m._normalize_allowed_groups(hostile(exc))
    assert SECRET not in str(ei.value)


@pytest.mark.parametrize("cls", [str, list, tuple, dict, bytes])
def test_spoofs_attest_nothing(cls):
    assert m._plain_capped(spoof(cls), 100) is None
    assert m._render_source(spoof(cls)) == ""


def test_honest_subclasses_still_pass():
    class MyStr(str):
        pass

    assert m._plain_capped(MyStr("personal"), 100) == "personal"
    assert m._render_source(MyStr("hello world")) == "hello world"
    assert m._normalize_allowed_groups(["personal"]) == ["personal"]


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records):
        self._r = records

    async def execute_query(self, *a, **k):
        return _Res(self._r)


def _run(records):
    g = SimpleNamespace(driver=_Driver(records))
    return asyncio.run(
        m.get_l2_semantic_context_with_sources(g, "Alice"))


@pytest.mark.parametrize("exc", EXCS[:2])
def test_records_member_item_hostile(exc):
    assert _run(hostile(exc)) == (None, [])
    assert _run([hostile(exc)]) == (None, [])
    rec = {"uuid": "comm1", "group_id": "personal", "level": 1,
           "members": [hostile(exc)]}
    assert _run([rec]) == (None, [])
    rec2 = {"uuid": "comm1", "group_id": "personal", "level": 1,
            "members": [{"uuid": "mem1", "group_id": "personal",
                         "tainted": False,
                         "provenance": [hostile(exc)]}]}
    assert _run([rec2]) == (None, [])


def test_honest_full_path_unchanged():
    rec = {"uuid": "comm1", "group_id": "personal", "level": 1,
           "members": [{"uuid": "mem1", "group_id": "personal",
                        "tainted": False,
                        "provenance": [{"uuid": "src1",
                                        "group_id": "personal",
                                        "origin_class": "owner",
                                        "content": "Alice likes tea"}]}]}
    text, ids = _run([rec])
    assert ids == ["comm1", "src1"]
    assert "Alice likes tea" in text
