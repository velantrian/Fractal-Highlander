"""Hardening: hostile __class__ vs quality_check record/label/state gates.

isinstance(record, dict) in _record_field/_state_field and
isinstance(value, str) in _clean_label consulted __class__, so a hostile
property raising KeyboardInterrupt/SystemExit/custom BaseException
escaped verbatim with its secret through summarize_graph_quality, and
__class__=dict/str spoofs crashed raw in dict.get/str.__len__ (probe
HOLES=25/29 x2, 2026-12-17). Classification is by real type now; honest
str/dict subclasses still read through the base class, and a hostile
record is a malformed row, never a crash or a clean-looking total.
"""
import pytest

from queries import quality_check as qc

SECRET = "SECRET-quality-probe"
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
        __class__ = cls
    return S()


@pytest.mark.parametrize("exc", EXCS)
def test_record_field_hostile_class_is_no_getter(exc):
    assert qc._record_field(_hostile(exc), "cnt") is None


@pytest.mark.parametrize("exc", EXCS)
def test_clean_label_hostile_class_is_none(exc):
    assert qc._clean_label(_hostile(exc)) is None


@pytest.mark.parametrize("exc", EXCS)
def test_state_field_hostile_class_fails_closed(exc):
    assert qc._state_field(_hostile(exc)) == (True, None)


@pytest.mark.parametrize("exc", EXCS)
def test_summarize_hostile_record_is_malformed(exc):
    summary = qc.summarize_graph_quality([_hostile(exc)], [])
    assert summary["malformed_records"] == 1
    assert summary["total_nodes"] == 0


@pytest.mark.parametrize("exc", EXCS)
def test_summarize_hostile_label_is_malformed(exc):
    summary = qc.summarize_graph_quality(
        [{"labels": [_hostile(exc)], "cnt": 1}], [])
    assert summary["malformed_records"] == 1
    assert summary["node_breakdown"] == {}


def test_spoofed_dict_and_str_are_malformed_not_raw_type_error():
    assert qc._record_field(_spoof(dict), "cnt") is None
    assert qc._clean_label(_spoof(str)) is None
    assert qc._state_field(_spoof(dict)) == (True, None)
    assert qc.summarize_graph_quality(
        [_spoof(dict)], [])["malformed_records"] == 1
    assert qc.summarize_graph_quality(
        [{"labels": [_spoof(str)], "cnt": 1}], [])["malformed_records"] == 1


def test_honest_controls_unchanged():
    class HonestStr(str):
        pass

    class HonestDict(dict):
        def get(self, key, default=None):
            return "forged"

    assert qc._clean_label(HonestStr(" Person ")) == "Person"
    assert qc._clean_label("Person") == "Person"
    # Dict subclass read through the base class, forged get ignored.
    assert qc._record_field(HonestDict(cnt=3), "cnt") == 3
    assert qc._record_field({"cnt": 2}, "cnt") == 2
    assert qc._state_field({"state": "deleted"}) == (True, "deleted")
    assert qc._state_field({}) == (False, None)
    summary = qc.summarize_graph_quality(
        [{"labels": ["Person"], "cnt": 2}], [{"cnt": 1}])
    assert summary["total_nodes"] == 2
    assert summary["total_edges"] == 1
    assert summary["malformed_records"] == 0
