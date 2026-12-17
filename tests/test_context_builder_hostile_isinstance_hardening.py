"""Hostile __class__ must not escape context_builder (2026-12-17).

isinstance() consults a hostile __class__ property: it raised
KeyboardInterrupt/SystemExit(secret) verbatim through _one_line,
_bounded_iterable, _record_get/_record_field_or_unreadable,
_edge_field attributes, entity_name and relationship_type, and
__class__ spoofs crashed base-class reads with raw TypeError
(probe HOLES=24/39). _real_isinstance uses type() only; honest
subclasses still pass and read via the base class.
"""
import asyncio

import pytest

from queries import context_builder as cb

SECRET = "SECRET-LEAK-0920"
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
def test_one_line_hostile_class(exc):
    assert cb._one_line(_hostile(exc), 80) is None


@pytest.mark.parametrize("exc", EXCS)
def test_bounded_iterable_hostile_class(exc):
    assert cb._bounded_iterable(_hostile(exc)) is False


@pytest.mark.parametrize("exc", EXCS)
def test_record_reads_hostile_class(exc):
    h = _hostile(exc)
    assert cb._record_get(h, "uuid") is None
    assert cb._record_field_or_unreadable(h, "deleted") is cb._UNREADABLE


@pytest.mark.parametrize("exc", EXCS)
def test_edge_attributes_hostile_class(exc):
    class Edge:
        deleted = None
        attributes = _hostile(exc)
    assert cb._edge_field(Edge(), "deleted") is None


@pytest.mark.parametrize("exc", EXCS)
def test_entity_name_hostile_class(exc):
    assert asyncio.run(cb.build_agent_context(object(), _hostile(exc))) is None


@pytest.mark.parametrize("cls", [str, dict, list])
def test_spoofed_class_attests_nothing(cls):
    s = _spoof(cls)
    assert cb._one_line(s, 80) is None
    assert cb._bounded_iterable(s) is False
    assert cb._record_get(s, "uuid") is None
    assert cb._record_field_or_unreadable(s, "deleted") is cb._UNREADABLE
    assert asyncio.run(cb.build_agent_context(object(), s)) is None


def test_relationship_type_hostile_class_defaults():
    class Edge:
        source_node_uuid = "aaaa1111"
        target_node_uuid = "bbbb2222"
        group_id = "personal"
        deleted = None
        erasure_quarantined = None
        erasure_quarantine = None
        invalid_at = None
        expired_at = None
        valid_at = None
        attributes = {}
        relationship_type = _hostile(KeyboardInterrupt)

    class Res:
        edges = [Edge()]

    class G:
        driver = None

        async def search_(self, **kw):
            return Res()

    # Falls back to RELATES_TO, then honestly returns None (no driver)
    # instead of escaping KeyboardInterrupt(secret).
    assert asyncio.run(cb.build_agent_context(G(), "Ada")) is None


def test_honest_subclasses_still_pass():
    class MyStr(str):
        pass

    class MyDict(dict):
        pass

    assert cb._one_line(MyStr("Ada Lovelace"), 80) == "Ada Lovelace"
    assert cb._record_get(MyDict(uuid="u1"), "uuid") == "u1"
    assert cb._record_field_or_unreadable(MyDict(deleted=None), "deleted") is None
    assert cb._bounded_iterable([1]) is True
    assert cb._bounded_iterable(iter([1])) is True
