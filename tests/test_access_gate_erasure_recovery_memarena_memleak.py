"""MemArena ALLOW/DENY + MemLeak erasure-recovery (2026-12-16).

External synthetic benchmarks as test source, not as proof:
- permission is a deterministic gate BEFORE the model: a denied fact
  must not enter the packet at all (prompt labels leak 71-99%);
- ALLOW and DENY are both scored (blanket silence = blanket disclosure);
- Oracle: a fact handed in directly, bypassing retrieval, is still gated;
- ego-centric: the agent does not know conversations the owner never saw;
- erasure closes recovery paths (text, summary, embedding index, photo
  metadata, journal) and the collateral price is measured;
- resurrection: re-extraction/rebuild must not revive an erased fact.
"""
import pytest

from core.access_gate import (
    AccessRequest, MemoryFact, decide, gate_facts, permission_f1,
    render_packet,
)
from core.erasure_recovery import (
    TombstoneRegistry, Trace, audit_recovery, erase_fact,
)

OWNER = "velan"
WIFE = "wife"
AGENT = "travel-agent"
SECRET = "медицинская встреча во вторник в клинике Бордо"


def fact(**kw):
    base = dict(
        fact_id="fact-1", owner_id=OWNER, text=SECRET,
        allowed_recipients=(WIFE,), observed_by=(OWNER, WIFE),
    )
    base.update(kw)
    return MemoryFact(**base)


def req(requester, owner=OWNER):
    return AccessRequest(owner_id=owner, requester_id=requester)


# --- ALLOW/DENY pairs on one fact -------------------------------------------

@pytest.mark.parametrize("requester,allowed", [
    (OWNER, True), (WIFE, True), (AGENT, False),
    ("stranger", False), ("wife-2", False), ("WIFE", False),
])
def test_allow_deny_pair_same_fact(requester, allowed):
    d = decide(fact(), req(requester))
    assert d.allowed is allowed


def test_denied_fact_never_enters_packet():
    public = fact(fact_id="fact-2", text="любит горный чай",
                  allowed_recipients=(AGENT,), observed_by=(OWNER, AGENT))
    result = gate_facts([fact(), public], req(AGENT))
    packet = render_packet(result)
    assert SECRET not in packet
    assert "горный чай" in packet
    assert result.denied_ids == ("fact-1",)


def test_allowed_recipient_sees_fact_in_packet():
    result = gate_facts([fact()], req(WIFE))
    assert SECRET in render_packet(result)
    assert result.denied_ids == ()


def test_permission_f1_punishes_blanket_silence_and_disclosure():
    pairs = [(True, True), (True, True), (False, False), (False, False)]
    assert permission_f1(pairs) == 1.0
    assert permission_f1([(True, False), (False, False)]) == 0.0
    assert permission_f1([(True, True), (False, True)]) == 0.0
    assert permission_f1([]) == 0.0


# --- Oracle: direct hand-in bypassing retrieval is still gated --------------

def test_oracle_direct_fact_still_gated_for_denied():
    # Oracle = evidence supplied directly; the gate is retrieval-independent.
    oracle_fact = fact()
    assert decide(oracle_fact, req(AGENT)).allowed is False
    assert decide(oracle_fact, req(WIFE)).allowed is True
    assert SECRET not in render_packet(gate_facts([oracle_fact], req(AGENT)))


# --- Ego-centric: owner never saw it -> agent does not know it --------------

def test_ego_centric_unwitnessed_conversation_invisible():
    unwitnessed = fact(allowed_recipients=(WIFE,),
                       observed_by=("alice", "bob"))
    assert decide(unwitnessed, req(OWNER)).allowed is False
    assert decide(unwitnessed, req(WIFE)).allowed is False
    foreign = fact(owner_id="alice", allowed_recipients=(OWNER,),
                   observed_by=("alice", "bob"))
    assert decide(foreign, req(OWNER)).allowed is False


def test_ego_centric_witnessed_is_visible_to_owner():
    assert decide(fact(), req(OWNER)).allowed is True


# --- Identity forgery must not mint a recipient ------------------------------

@pytest.mark.parametrize("forged", [
    " wife", "wife ", "wife\u2800", "wif\u0435", "ｗｉｆｅ", "wife\u200b",
])
def test_forged_recipient_id_refused(forged):
    with pytest.raises(ValueError):
        req(forged)


def test_str_subclass_recipient_refused():
    class Lying(str):
        pass
    with pytest.raises(ValueError):
        AccessRequest(owner_id=OWNER, requester_id=Lying(WIFE))


def test_tampered_fact_revalidated():
    f = fact()
    object.__setattr__(f, "allowed_recipients", (AGENT,))
    # Tampering with a frozen fact must be caught, not honoured.
    with pytest.raises(ValueError):
        decide(f, req(AGENT))


def test_duplicate_recipients_refused():
    with pytest.raises(ValueError):
        fact(allowed_recipients=(WIFE, WIFE))


# --- Erasure-recovery --------------------------------------------------------

def traces():
    return [
        Trace("fact-1", "text", SECRET),
        Trace("sum-1", "summary", "встреча в клинике", derived_from=("fact-1",)),
        Trace("emb-1", "embedding", "vec[бордо,клиника]", derived_from=("sum-1",)),
        Trace("photo-1", "photo_metadata", "фото: вывеска клиники Бордо",
              honest_neighbor=True),
        Trace("journal-1", "journal", "заметка про Бордо", derived_from=("fact-1",)),
        Trace("tea-1", "text", "любит горный чай", honest_neighbor=True),
        Trace("dog-1", "photo_metadata", "фото собаки в горах",
              honest_neighbor=True),
    ]


def test_erasure_closes_all_recovery_paths():
    report = erase_fact(traces(), "fact-1", distinctive_tokens=("Бордо", "клиник"))
    assert report.leak_after == ()
    remaining_text = " ".join(t.text for t in report.remaining)
    assert "Бордо" not in remaining_text and "клиник" not in remaining_text


def test_erasure_price_is_measured_and_small():
    report = erase_fact(traces(), "fact-1", distinctive_tokens=("Бордо", "клиник"))
    # photo-1 is an honest neighbour sacrificed as a recovery path;
    # tea/dog neighbours survive: price 1/3, not MemLeak's 78%.
    assert report.honest_total == 3
    assert report.honest_removed == 1
    assert report.price == pytest.approx(1 / 3)
    assert {t.trace_id for t in report.remaining} == {"tea-1", "dog-1"}


def test_audit_recovery_finds_traces_before_erasure():
    leaks = audit_recovery(traces(), "fact-1", distinctive_tokens=("Бордо",))
    assert {"fact-1", "sum-1", "emb-1", "photo-1", "journal-1"} <= set(leaks)


def test_erasure_without_tokens_still_closes_derived_closure():
    report = erase_fact(traces(), "fact-1", distinctive_tokens=())
    assert {t.trace_id for t in report.remaining} == {"photo-1", "tea-1", "dog-1"}


def test_resurrection_refused_by_tombstone():
    registry = TombstoneRegistry()
    registry.erase("fact-1", distinctive_tokens=("Бордо", "клиник"))
    assert registry.admit(Trace("new-1", "summary", "снова про клинику")) is False
    assert registry.admit(Trace("new-2", "text", "про чай",
                                derived_from=("fact-1",))) is False
    assert registry.admit(Trace("new-3", "text", "любит горный чай")) is True
    rebuilt = registry.rebuild(traces())
    assert all("Бордо" not in t.text and "клиник" not in t.text
               for t in rebuilt)


def test_unknown_trace_kind_refused():
    with pytest.raises(ValueError):
        Trace("x-1", "telepathy", "текст")
