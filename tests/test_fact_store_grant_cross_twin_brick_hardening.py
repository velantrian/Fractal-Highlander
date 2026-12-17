"""Grant must not brick the store with a cross-twin audience.

write_fact validates through MemoryFact, whose cross check refuses a
skeleton twin of the owner in the audience and an allowed/observed
twin pair. grant_recipient validated each list alone, so granting
"ve1an" (twin of owner "velan") or "trave1" (twin of observer
"travel") returned True and stored an audience records() refused
forever -- no delete path, a bricked store attested as success.
Grant now runs the same cross check before UPDATE; revoke only
shrinks the audience and stays able to remove a tampered spelling.
"""
import pytest

from core.fact_store import FactStore


def _store():
    store = FactStore(":memory:")
    store.write_fact("velan", "fact", fact_id="F-1",
                     allowed_recipients=("wife",),
                     observed_by=("travel",))
    return store


@pytest.mark.parametrize("recipient", [
    "ve1an",    # l/1 twin of owner velan
    "veIan",    # I/l twin of owner
    "trave1",   # l/1 twin of observer travel
    "traveI",   # I/l twin of observer
])
def test_grant_cross_twin_refused_and_store_readable(recipient):
    store = _store()
    with pytest.raises(ValueError):
        store.grant_recipient("velan", "F-1", recipient)
    # Rollback: previous audience intact, records still readable,
    # and a later honest grant still works.
    [(allowed, observed)] = [(r.allowed_recipients, r.observed_by)
                             for r in store.records("velan")]
    assert allowed == ("wife",)
    assert observed == ("travel",)
    assert store.grant_recipient("velan", "F-1", "sister") is True
    [(allowed, _)] = [(r.allowed_recipients, r.observed_by)
                      for r in store.records("velan")]
    assert allowed == ("wife", "sister")


@pytest.mark.parametrize("recipient", [
    "velan",    # exact owner: MemoryFact allows, grant must too
    "travel",   # exact observer also allowed (same spelling)
    "wife",     # already granted: idempotent True
    "sister",   # honest new recipient
    "ve1a",     # twin-shaped but not a twin of owner/observer
])
def test_grant_honest_recipients_still_work(recipient):
    store = _store()
    assert store.grant_recipient("velan", "F-1", recipient) is True
    [record] = store.records("velan")
    assert recipient in record.allowed_recipients


def test_revoke_can_remove_tampered_cross_twin():
    # A row tampered into the bricked state: revoke of the offending
    # spelling must still shrink the audience back to readable.
    store = _store()
    store._conn.execute(
        "UPDATE facts SET allowed_recipients=? WHERE fact_id=?",
        ('["wife", "ve1an"]', "F-1"))
    store._conn.commit()
    with pytest.raises(ValueError):
        store.records("velan")
    assert store.revoke_recipient("velan", "F-1", "ve1an") is True
    [record] = store.records("velan")
    assert record.allowed_recipients == ("wife",)


def test_grant_refused_on_tampered_cross_twin_row():
    # Granting anything honest onto an already cross-twin row must
    # not attest success over an unreadable audience.
    store = _store()
    store._conn.execute(
        "UPDATE facts SET allowed_recipients=? WHERE fact_id=?",
        ('["wife", "trave1"]', "F-1"))
    store._conn.commit()
    with pytest.raises(ValueError):
        store.grant_recipient("velan", "F-1", "sister")
