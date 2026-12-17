"""Страж probe 2026-12-16 16:16: tuple lane, receipt containers,
forged receipt, persist flood eviction, duplicate turn_id."""
import pytest

from core import persist_outcomes as po
from core.context_guard import recall_guard_fields
from core.conversation_buffer import ConversationBuffer
from core.types import ContextReceipt, ContextResult, SearchResult

BLANK = "\u2800"


class _EvilDict(dict):
    def __contains__(self, k):
        return False

    def get(self, k, d=None):
        return d


# 1. SearchResult tuple lane == list lane: plain copy, identity, truncated

def test_tuple_lane_evil_dict_twin_refused():
    item = _EvilDict(uuid="ep" + BLANK + "twin", group_id="personal" + BLANK,
                     text_truncated=True, score=1)
    with pytest.raises(ValueError):
        SearchResult(episodes=(item,))


def test_tuple_lane_plain_copy_mutation_isolated():
    item = {"uuid": "e1", "score": 1, "nested": {"x": 1}}
    r = SearchResult(episodes=(item,))
    item["uuid"] = "evil" + BLANK
    item["text_truncated"] = True
    item["nested"]["x"] = 99
    assert isinstance(r.episodes, tuple)
    assert type(r.episodes[0]) is dict
    assert r.episodes[0] == {"uuid": "e1", "score": 1, "nested": {"x": 1}}
    assert r.truncated is False


def test_tuple_lane_truncated_attested():
    r = SearchResult(episodes=({"uuid": "e1", "text_truncated": True},))
    assert r.truncated is True
    r2 = SearchResult(edges=(_EvilDict(uuid="e2", label_truncated=True),))
    assert r2.truncated is True


# 2. ContextReceipt containers immutable + forged receipt refused

def test_receipt_containers_immutable():
    cr = ContextReceipt(status="OK", source_ids=["a"],
                        source_counts={"episodes": 1})
    with pytest.raises((TypeError, AttributeError)):
        cr.source_ids.append("evil" + BLANK + "twin")
    with pytest.raises((TypeError, AttributeError)):
        cr.source_ids += ["x"] * 20000
    with pytest.raises((TypeError, AttributeError)):
        cr.source_counts["episodes"] = 10 ** 12
    with pytest.raises((TypeError, AttributeError)):
        cr.source_counts.update({"banana": 5})
    # Existing consumer API preserved: list/dict equality, index, lookup.
    assert cr.source_ids == ["a"] and cr.source_ids[0] == "a"
    assert cr.source_counts == {"episodes": 1}
    assert cr.source_counts["episodes"] == 1 and "a" in cr.source_ids


def test_receipt_tamper_not_attested_by_recall_guard():
    cr = ContextReceipt(status="OK", source_ids=["a"],
                        source_counts={"episodes": 1},
                        context_sha256="a" * 64, token_estimate=5)
    assert recall_guard_fields(cr)["recall_derived"] is True
    dict.__setitem__(cr.source_counts, "episodes", 10 ** 12)
    assert recall_guard_fields(cr)["recall_derived"] is False


def test_context_result_refuses_forged_receipt():
    er = object.__new__(ContextReceipt)
    object.__setattr__(er, "status", "OK")
    object.__setattr__(er, "authoritative", True)
    with pytest.raises((TypeError, ValueError)):
        ContextResult(text="hi", token_estimate=1, receipt=er)


def test_context_result_refuses_tampered_and_subclass_receipt():
    cr = ContextReceipt(status="OK", source_ids=["a"],
                        source_counts={"episodes": 1})
    object.__setattr__(cr, "authoritative", True)
    with pytest.raises((TypeError, ValueError)):
        ContextResult(text="hi", token_estimate=1, receipt=cr)

    class EvilReceipt(ContextReceipt):
        @property
        def status(self):
            return "OK"

    # Subclass construction itself may refuse (property without
    # setter); either way it never reaches a ContextResult.
    with pytest.raises((TypeError, ValueError, AttributeError)):
        ContextResult(text="hi", token_estimate=1, receipt=EvilReceipt())
    forged = object.__new__(EvilReceipt)
    with pytest.raises((TypeError, ValueError)):
        ContextResult(text="hi", token_estimate=1, receipt=forged)


def test_context_result_accepts_honest_receipt():
    cr = ContextReceipt(status="OK", source_ids=["a"],
                        source_counts={"episodes": 1})
    c = ContextResult(text="hi", token_estimate=1, receipt=cr)
    assert c.receipt is cr and c.receipt.authoritative is False


# 3. persist_outcomes: foreign flood must not evict / take over

@pytest.fixture(autouse=True)
def _clean():
    po.clear()
    yield
    po.clear()


def _flood(owner, n=None):
    for i in range(n or po.MAX_ENTRIES + 5):
        po.record(f"chat:flood{i}",
                  {"status": "failed", "episode_uuid": None, "error": "x"},
                  user_id=owner)


def test_foreign_flood_keeps_terminal_and_owner():
    pid = "chat:aaa1"
    assert po.record(pid, {"status": "persisted", "episode_uuid": "ep1",
                           "error": None}, user_id="velan")
    _flood("mallory")
    got = po.get(pid, user_id="velan")
    assert got is not None and got["status"] == "persisted"
    assert not po.record(pid, {"status": "failed", "episode_uuid": None,
                               "error": "forged"}, user_id="mallory")
    assert po.get(pid, user_id="velan")["episode_uuid"] == "ep1"


def test_foreign_flood_keeps_pending_owner():
    po.mark_pending("chat:pend1", user_id="velan")
    _flood("mallory")
    assert not po.record("chat:pend1",
                         {"status": "persisted", "episode_uuid": "epX",
                          "error": None}, user_id="mallory")
    assert po.record("chat:pend1",
                     {"status": "persisted", "episode_uuid": "epX",
                      "error": None}, user_id="velan")
    assert po.get("chat:pend1", user_id="velan")["status"] == "persisted"


def test_evicted_id_not_reusable_by_other_owner_or_verdict():
    # Even when eviction honestly happens (same-owner volume), the id
    # must not be reborn under another owner / different verdict.
    pid = "chat:own1"
    assert po.record(pid, {"status": "persisted", "episode_uuid": "ep1",
                           "error": None}, user_id="velan")
    _flood("velan")  # own volume may evict own oldest
    assert not po.record(pid, {"status": "failed", "episode_uuid": None,
                               "error": "forged"}, user_id="mallory")
    assert not po.record(pid, {"status": "failed", "episode_uuid": None,
                               "error": "forged"}, user_id="velan")


def test_registry_stays_bounded_under_flood():
    _flood("mallory", po.MAX_ENTRIES * 2)
    assert len(po._outcomes) <= po.MAX_ENTRIES


# 4. conversation_buffer duplicate turn_id

def test_duplicate_turn_id_different_turn_refused():
    b = ConversationBuffer(max_messages=100)
    b.add_message("user", "q0", turn_id="same-id")
    b.add_message("assistant", "a0", turn_id="same-id")
    with pytest.raises(ValueError):
        b.add_message("user", "q1", turn_id="same-id")
    with pytest.raises(ValueError):
        b.add_message("assistant", "a1", turn_id="same-id")
    assert [t for t, _ in b.get_last_n_turns(3)] == ["same-id"]


def test_turn_id_pair_and_idempotent_retry_stay_legal():
    b = ConversationBuffer(max_messages=100)
    b.add_message("user", "q", turn_id="t1")
    b.add_message("user", "q", turn_id="t1")  # identical retry: no-op
    b.add_message("assistant", "a", turn_id="t1")
    b.add_message("assistant", "a", turn_id="t1")  # identical retry
    assert len(b.get_recent_messages(10)) == 2
    b.add_turn("q2", "a2")  # minted pair still works
    assert len(b.get_last_n_turns(2)) == 2
