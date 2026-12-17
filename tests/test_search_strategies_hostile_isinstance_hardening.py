"""search_strategies hostile isinstance/property hardening (2026-12-17).

Plain isinstance consulted a hostile ``__class__`` property, so a
RuntimeError/KeyboardInterrupt/SystemExit carrying a secret escaped
verbatim from _plain_str/_edge_list/_edge_flag/_parse_moment, and a
spoofed ``__class__ = str/list/tuple/dict`` crashed the unbound
base-class read with a raw TypeError. Sync edge-property reads caught
only Exception, so a forged interrupt on group_id/deleted/invalid_at/
attributes escaped instead of failing closed. Classification is by
real type now; honest subclasses still pass and read via base class.
Probe before fix: HOLES=40/65; after: 0/65 twice.
"""
from datetime import datetime, timedelta, timezone, tzinfo
from types import SimpleNamespace

import pytest

import queries.search_strategies as ss

SECRET = "SECRET-search-strategies-hostile"
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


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


def _edge(**kw):
    base = dict(group_id="personal", uuid="u-1", source_node_uuid="a",
                relationship_type="REL", target_node_uuid="b",
                invalid_at=None, expired_at=None, valid_at=None)
    base.update(kw)
    return SimpleNamespace(**base)


def _prop_edge(name, exc_type):
    class E:
        group_id = "personal"
        uuid = "u-1"
        source_node_uuid = "a"
        relationship_type = "REL"
        target_node_uuid = "b"
        invalid_at = None
        expired_at = None
        valid_at = None

    def getter(self):
        raise exc_type(SECRET)

    setattr(E, name, property(getter))
    return E()


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_class_attests_nothing(exc):
    assert ss._plain_str(_hostile(exc)) is None
    assert ss._clean_group_id(_hostile(exc)) is None
    assert ss._one_line(_hostile(exc)) == "?"
    assert list(ss._edge_list(_hostile(exc))) == []
    assert ss._parse_moment(_hostile(exc)) is None
    assert ss._current_edges([_edge(attributes=_hostile(exc))],
                             ["personal"]) == []
    assert ss._current_edges([_edge()], [_hostile(exc)]) == []
    assert ss._current_edges([_hostile(exc)], ["personal"]) == []


@pytest.mark.parametrize("cls", [str, list, tuple, dict])
def test_spoofed_class_attests_nothing(cls):
    assert ss._plain_str(_spoof(cls)) is None
    assert list(ss._edge_list(_spoof(cls))) == []
    assert ss._parse_moment(_spoof(cls)) is None


def test_spoofed_dict_attributes_block():
    assert ss._current_edges([_edge(attributes=_spoof(dict))],
                             ["personal"]) == []


@pytest.mark.parametrize("exc", EXCS)
@pytest.mark.parametrize("prop", ["group_id", "deleted", "invalid_at",
                                  "attributes"])
def test_raising_property_fails_closed(exc, prop):
    assert ss._current_edges([_prop_edge(prop, exc)], ["personal"]) == []


@pytest.mark.parametrize("exc", EXCS)
def test_raising_uuid_keeps_edge_without_identity(exc):
    kept = ss._current_edges([_prop_edge("uuid", exc)], ["personal"])
    assert len(kept) == 1
    line = ss.format_edge(_prop_edge("source_node_uuid", exc))
    assert "?" in line and SECRET not in line


@pytest.mark.parametrize("exc", EXCS)
def test_hostile_flag_agreement_eq_blocks(exc):
    class EvilStr(str):
        def __eq__(self, other):
            raise exc(SECRET)

        __hash__ = str.__hash__

    edge = _edge(deleted=EvilStr("x"), attributes={"deleted": EvilStr("x")})
    assert ss._current_edges([edge], ["personal"]) == []


def test_hostile_now_refused_cleanly():
    class EvilDT(datetime):
        def __sub__(self, other):
            raise KeyboardInterrupt(SECRET)

    now = EvilDT(2026, 12, 17, tzinfo=timezone.utc)
    with pytest.raises(TypeError):
        ss._recent_edges([_edge()], ["personal"], now=now)

    class EvilTZ(tzinfo):
        def utcoffset(self, dt):
            raise KeyboardInterrupt(SECRET)

    with pytest.raises(TypeError):
        ss._recent_edges([_edge()], ["personal"],
                         now=datetime(2026, 12, 17, tzinfo=EvilTZ()))


def test_honest_subclasses_still_pass():
    class MyStr(str):
        pass

    class MyList(list):
        pass

    class MyTuple(tuple):
        pass

    class MyDict(dict):
        pass

    assert ss._plain_str(MyStr("abc")) == "abc"
    assert ss._clean_group_id(MyStr("personal")) == "personal"
    assert list(ss._edge_list(MyList([1, 2]))) == [1, 2]
    assert list(ss._edge_list(MyTuple((1, 2)))) == [1, 2]
    assert len(ss._current_edges([_edge()], ["personal"])) == 1
    assert ss._current_edges(
        [_edge(attributes=MyDict(deleted=True))], ["personal"]) == []
    assert ss._parse_moment(
        MyStr("2026-12-17T00:00:00+00:00")) is not None
    now = datetime.now(timezone.utc)
    recent = _edge(valid_at=now - timedelta(hours=1))
    assert len(ss._recent_edges([recent], ["personal"], now=now)) == 1
