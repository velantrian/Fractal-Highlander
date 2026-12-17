"""Skeleton twins in persist_outcomes (probed 2026-12-16).

chat:l1 beside chat:I1, chat:O0 beside chat:00, Chat:abc beside
chat:abc minted parallel registry entries rendering as one id;
twin-spelled owners split eviction counts. Mixed-script twins were
already refused by _clean_id. S/5, Z/2, B/8, rn/m, cl/d stay distinct.
"""
import pytest

from core import persist_outcomes as p

PEND = {"status": "pending", "episode_uuid": None, "error": None}
DONE = {"status": "persisted", "episode_uuid": "ep1", "error": None}


@pytest.fixture(autouse=True)
def _clean():
    p.clear()
    yield
    p.clear()


@pytest.mark.parametrize("a,b", [
    ("chat:l1", "chat:I1"), ("chat:O0", "chat:00"),
    ("chat:log1", "chat:logl"), ("chat:data_o", "chat:data_0"),
    ("Chat:abc", "chat:abc"), ("chat:ace", "chat:асе"),
])
def test_twin_id_cannot_mint_parallel_entry(a, b):
    assert p.record(a, dict(PEND), user_id="velan")
    assert not p.record(b, dict(DONE), user_id="mallory")
    assert p.get(b, user_id="mallory") is None
    assert p.get(a, user_id="velan")["status"] == "pending"


def test_singleton_twin_shaped_id_stays_valid():
    assert p.record("chat:l1", dict(DONE), user_id="velan")
    assert p.get("chat:l1", user_id="velan")["persist_id"] == "chat:l1"


@pytest.mark.parametrize("a,b", [
    ("chat:s5", "chat:55"), ("chat:z2", "chat:22"),
    ("chat:b8", "chat:88"), ("chat:rn1", "chat:m1"),
    ("chat:cl1", "chat:d1"),
])
def test_distinct_lookalikes_stay_distinct(a, b):
    assert p.record(a, dict(PEND), user_id="velan")
    assert p.record(b, dict(PEND), user_id="velan")


def test_twin_owner_cannot_complete_or_read():
    assert p.record("chat:x1", dict(PEND), user_id="ace")
    assert not p.record("chat:x1", dict(DONE), user_id="асе")
    assert p.get("chat:x1", user_id="асе") is None
    assert p.record("chat:x1", dict(DONE), user_id="ace")


def test_twin_of_evicted_id_stays_evicted(monkeypatch):
    monkeypatch.setattr(p, "MAX_ENTRIES", 2)
    assert p.record("chat:l1", dict(DONE), user_id="velan")
    assert p.record("chat:a1", dict(PEND), user_id="velan")
    assert p.record("chat:a2", dict(PEND), user_id="velan")  # evicts l1
    assert p.get("chat:l1", user_id="velan") is None
    assert not p.record("chat:I1", dict(DONE), user_id="mallory")
    # identical repeat by the owner may still re-store
    assert p.record("chat:l1", dict(DONE), user_id="velan")


def test_twin_owners_share_eviction_budget(monkeypatch):
    monkeypatch.setattr(p, "MAX_ENTRIES", 6)
    for i in range(3):
        assert p.record(f"chat:h{i}", dict(PEND), user_id="honest")
    for i, owner in enumerate(["ace", "ace", "асе", "асе"]):
        assert p.record(f"chat:f{i}", dict(PEND), user_id=owner)
    for i in range(3):
        assert p.get(f"chat:h{i}", user_id="honest") is not None
