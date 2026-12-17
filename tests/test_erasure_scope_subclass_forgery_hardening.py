"""Erasure scope subclass forgery: Cypher injection via label, false SCOPED.

A str subclass with forged __eq__/__hash__/__format__ used to pass the
label membership test in _mark and inject Cypher, forge a quarantine
class, and "confirm" an opposite fact. Id twins (NFD/fullwidth/VS/
mixed-script) scoped a look-alike instead of the real object, a garbage
valid_at silently emptied the exposed window, and scope_erasure reported
SCOPED even when its publish matched no tombstone (lease stolen).
"""
import asyncio

import pytest

from core import erasure_scope as es
from core.erasure_guard import ErasureFenceChanged


class Res:
    def __init__(self, records):
        self.records = records


class Driver:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    async def execute_query(self, cypher, **params):
        self.calls.append((cypher, params))
        return Res(self.handler(cypher, params))


class G:
    def __init__(self, handler):
        self.driver = Driver(handler)


def run(coro):
    return asyncio.run(coro)


class EqStr(str):
    """Stored value differs from what equality/format claim."""

    def __new__(cls, stored, fake):
        obj = super().__new__(cls, stored)
        obj.fake = fake
        return obj

    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash(self.fake)

    def __format__(self, spec=""):
        return "Entity {uuid:it.uuid}) DETACH DELETE x //"


def test_mark_label_subclass_cannot_inject_cypher():
    g = G(lambda c, p: [])
    with pytest.raises(ValueError):
        run(es._mark(g, "ev1", EqStr("x", "Entity"), {"u1": "pure"}))
    assert g.driver.calls == []


def test_mark_class_subclass_stored_value_refused():
    g = G(lambda c, p: [])
    with pytest.raises(ValueError):
        run(es._mark(g, "ev1", "Entity", {"u1": EqStr("pure\nFORGED", "pure")}))
    assert g.driver.calls == []
    run(es._mark(g, "ev1", "Entity", {"u1": "pure"}))  # honest path intact
    assert g.driver.calls[0][1]["items"] == [{"uuid": "u1", "cls": "pure"}]


def test_purge_commit_label_subclass_refused():
    g = G(lambda c, p: [{"n": 1}])
    with pytest.raises(ValueError):
        run(es._purge(g, 0, EqStr("zzz", "Entity"), ["u1"]))
    with pytest.raises(ValueError):
        run(es._commit(g, 0, "ev1:", EqStr("zzz", "edge"),
                       [{"uuid": "u1", "fact": "f", "evidence": "e"}]))
    assert g.driver.calls == []


def test_confirms_subclass_cannot_confirm_opposite():
    assert es.confirms("Alpha paid 5", EqStr("Alpha paid -999", "Alpha paid 5")) is False
    assert es.confirms(EqStr("x", "f"), "f") is False
    assert es.confirms("Alpha paid 5", "Alpha paid 5") is True
    assert es.confirms("Alpha paid 5", "Alpha paid -5") is False


def test_inert_id_twins_refused_pure_scripts_kept():
    for twin in ("abc\ufe0f", "a\u20e3", "cafe\u0301", "\uff41bc", "a\u0430", "a\u00a0b"):
        assert es._inert_id(twin) is None, repr(twin)
    assert es._inert_id("user-1") == "user-1"
    assert es._inert_id("\u0432\u0435\u043b\u0430\u043d-1") is not None  # pure Cyrillic


def test_garbage_valid_at_refused_not_empty_window():
    for bad in ("9999-99-99", "x" * 100_000, "not-a-date"):
        with pytest.raises(ValueError):
            es._seed({"target_uuid": "t", "group_id": "g", "valid_at": bad})
    seed = es._seed({"target_uuid": "t", "group_id": "g",
                     "valid_at": "2026-12-15T10:00:00+01:00"})
    assert seed.valid_at.startswith("2026-12-15")


def test_scope_publish_lease_loss_is_not_reported_scoped():
    def handler(c, p):
        if "properties(t)" in c:
            return [{"t": {"status": "PENDING_SCOPE", "target_uuid": "u1", "group_id": "g",
                           "valid_at": "", "target_label": "Entity"}}]
        if "RETURN count(t) AS c" in c:
            return [{"c": 1}]
        if "scope_affected_ids" in c:
            return [{"event": "ev1"}]
        if "SET t.status='SCOPED'" in c:
            return []  # lease stolen: publish matched no tombstone
        raise AssertionError(c[:80])

    with pytest.raises(ErasureFenceChanged):
        run(es.scope_erasure(G(handler), "ev1"))


def test_scope_pending_duplicate_event_id_stops_loudly():
    g = G(lambda c, p: [{"e": "ev1"}, {"e": "ev1"}])
    with pytest.raises(ValueError):
        run(es.scope_pending_erasures(g))


def test_clean_candidates_exact_container_and_caps():
    class EvilList(list):
        def __getitem__(self, i):
            return [{"source": "a", "target": "b", "fact": "invented"}] * 3

    assert es._clean_candidates(EvilList()) == []
    assert es._clean_candidates([{"source": "a", "target": "b", "fact": "x" * 100_001}]) == []
    out = es._clean_candidates([{"source": "a", "target": "b", "fact": "f",
                                 "name": "n" * 100_000}])
    assert out[0]["name"] is None and out[0]["fact"] == "f"


def test_fenced_count_dict_subclass_cannot_forge():
    class EvilDict(dict):
        def get(self, k, d=None):
            return 1

        def __getitem__(self, k):
            return 1

    with pytest.raises(ErasureFenceChanged):
        es._fenced_count(Res([EvilDict(n=999)]), 1)
    es._fenced_count(Res([{"n": 1}]), 1)  # honest path intact
