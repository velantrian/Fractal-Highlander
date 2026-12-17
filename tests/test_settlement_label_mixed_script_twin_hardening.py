"""Settlement decider/evidence label mixed-script twins (2026-12-16 probe).

_clean_id refused homoglyph twins, but _clean_label (decided_by,
evidence_ref, cancelled_by) did not: "V\\u0435lan" (Cyrillic e inside a
Latin name) audited as a second, visually identical decider beside
"Velan", and a forged audit carrying the twin recomputed its own
decision_hash in explain_settlement. Pure single-script words and a
bilingual two-word label stay legal (per-token check, central registry).
decision_hash also hashed a falsy non-str evidence_ref (0/False/[]/{})
as the empty reference instead of refusing the corrupt type.
"""
import pytest

from core.settlement import (
    cancel_pending_settlement,
    decision_hash,
    settle_unsettled_write,
)

TWIN = "V\u0435lan"          # Cyrillic small ie inside Latin "Velan"
GREEK_TWIN = "oper\u03b1tor"  # Greek alpha inside Latin "operator"


class _G:
    def __init__(self):
        self.calls = []
        self.driver = type("D", (), {
            "execute_query": lambda self_, q, **kw: self._run(q)})()

    async def _run(self, q):
        self.calls.append(q)
        return type("R", (), {"records": []})()


@pytest.mark.parametrize("label", [TWIN, GREEK_TWIN, "ticket " + TWIN,
                                   "ref-" + GREEK_TWIN])
def test_decision_hash_refuses_mixed_script_label_twin(label):
    with pytest.raises(ValueError):
        decision_hash("chat", "k1", "g1", "contained", label, None, None, ["u1"])
    with pytest.raises(ValueError):
        decision_hash("chat", "k1", "g1", "no_write", "alice",
                      "operator_attestation", label, [])


@pytest.mark.parametrize("label", ["Velan", "\u0412\u0435\u043b\u0430\u043d",
                                   "Velan \u0412\u0435\u043b\u0430\u043d",
                                   "operator-1", "caf\u00e9"])
def test_honest_single_script_labels_still_hash(label):
    assert decision_hash("chat", "k1", "g1", "contained", label,
                         None, None, ["u1"])


@pytest.mark.asyncio
async def test_settle_and_cancel_refuse_twin_before_any_query():
    g = _G()
    r = await settle_unsettled_write(
        g, kind="chat", key="k1", group_id="g1", outcome="contained",
        decided_by=TWIN, episode_uuids=["u1"])
    assert r["refused"] == "decided_by_required"
    r = await settle_unsettled_write(
        g, kind="chat", key="k1", group_id="g1", outcome="no_write",
        decided_by="alice", basis_kind="operator_attestation",
        evidence_ref="ref " + TWIN)
    assert r["refused"] == "bad_request"
    r = await cancel_pending_settlement(g, kind="chat", key="k1",
                                        cancelled_by=TWIN)
    assert r["refused"] == "bad_request"
    assert g.calls == []


@pytest.mark.parametrize("ref", [0, False, [], {}, 0.0])
def test_decision_hash_refuses_falsy_non_str_evidence_ref(ref):
    with pytest.raises(ValueError):
        decision_hash("chat", "k1", "g1", "contained", "alice",
                      None, ref, ["u1"])


def test_decision_hash_empty_and_none_evidence_ref_are_the_same():
    a = decision_hash("chat", "k1", "g1", "contained", "alice", None, "", ["u1"])
    b = decision_hash("chat", "k1", "g1", "contained", "alice", None, None, ["u1"])
    assert a == b
