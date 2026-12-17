"""safe_graphiti hostile-__class__ isinstance hardening (2026-12-17).

Before the fix isinstance consulted __class__: a hostile property
raising KeyboardInterrupt/SystemExit escaped _clean_str/_clean_text/
_clean_text_checked/_field verbatim with its secret, a spoofed
__class__=str/dict crashed the unbound base reads (str.__len__,
dict.items) with raw TypeError and was misclassified errored instead
of a clean drop, and a real frozenset lying __class__=set lost its
honest records (probe HOLES=22/43 -> 0/43). Classification is now by
real type (_real_isinstance, mirror of core.context_guard); honest
subclasses still pass and read via the base class.
"""
import pytest

from core import safe_graphiti as sg

SECRET = "SECRET-LEAK-0855"
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


def _raising(exc_type):
    class R:
        @property
        def __class__(self):
            raise exc_type(SECRET)
    return R()


def _spoof(real_cls):
    class S:
        @property
        def __class__(self):
            return real_cls
    return S()


class LyingStr(str):
    @property
    def __class__(self):
        return int


class LyingDict(dict):
    @property
    def __class__(self):
        return object


class LyingList(list):
    @property
    def __class__(self):
        return tuple


class LyingFrozen(frozenset):
    @property
    def __class__(self):
        return set


@pytest.mark.parametrize("exc", EXCS)
def test_raising_class_helpers_fail_clean(exc):
    assert sg._clean_str(_raising(exc)) is None
    assert sg._clean_text(_raising(exc)) == ""
    assert sg._clean_text_checked(_raising(exc)) == ("", False, True)
    assert sg._field(_raising(exc), "uuid") is None
    assert sg._as_item_list(_raising(exc)) == (None, 1)


@pytest.mark.parametrize("cls", [str, dict, list, tuple, set, frozenset, bytes])
def test_spoof_class_clean_str_refused(cls):
    assert sg._clean_str(_spoof(cls)) is None


def test_spoof_str_text_and_field_refused():
    assert sg._clean_text(_spoof(str)) == ""
    assert sg._clean_text_checked(_spoof(str)) == ("", False, True)
    assert sg._field(_spoof(dict), "uuid") is None


@pytest.mark.parametrize("cls", [list, set, frozenset, str, dict, tuple, bytes])
def test_spoof_container_not_materialised(cls):
    assert sg._as_item_list(_spoof(cls)) == (None, 1)


def test_lying_real_subclasses_keep_honest_data():
    assert sg._clean_str(LyingStr("u1"), identifier=True) == "u1"
    assert sg._clean_text(LyingStr("fact")) == "fact"
    assert sg._field(LyingDict(uuid="u1"), "uuid") == "u1"
    assert sg._as_item_list(LyingList([1, 2])) == ([1, 2], 0)
    assert sg._as_item_list(LyingFrozen({7})) == ([7], 0)


def test_entity_spoof_fields_are_clean_drops_not_errors():
    assert sg._entity_checked({"uuid": _spoof(str), "name": "Velan"}) is None
    assert sg._entity_checked({"uuid": "u1", "name": _spoof(str)}) is None
    assert sg._entity_checked(
        {"uuid": "u1", "name": "Velan", "node_type": _spoof(str)}) is None
    ent = sg._entity_checked(
        {"uuid": "u1", "name": "Velan", "summary": _spoof(str)})
    assert ent["summary"] == "" and ent["summary_invalid"] is True


def test_entity_lying_dict_and_str_delivered():
    ent = sg._entity_checked(
        LyingDict(uuid=LyingStr("u1"), name=LyingStr("Velan")))
    assert ent == {"uuid": "u1", "name": "Velan", "summary": "",
                   "node_type": "Entity"}


class _Results:
    def __init__(self, entities, edges):
        self.extracted_entities = entities
        self.extracted_edges = edges


def test_filter_spoof_uuid_is_drop_not_error():
    r = sg.filter_graphiti_results(
        _Results([{"uuid": _spoof(str), "name": "Velan"}], []))
    assert r["entities"] == []
    assert (r["dropped_entities"], r["errored_entities"]) == (1, 0)
    assert r["status"] == "PARTIAL"


def test_filter_lying_containers_delivered():
    r = sg.filter_graphiti_results(_Results(
        LyingList([LyingDict(uuid=LyingStr("u1"), name=LyingStr("Velan"))]),
        LyingList([])))
    assert [e["uuid"] for e in r["entities"]] == ["u1"]
    assert r["status"] == "OK" and r["errored_entities"] == 0


def test_filter_honest_unchanged():
    r = sg.filter_graphiti_results(
        _Results([{"uuid": "u1", "name": "Velan"}], []))
    assert r["status"] == "OK" and len(r["entities"]) == 1
    r = sg.filter_graphiti_results(_Results([], []))
    assert r["status"] == "EMPTY"
