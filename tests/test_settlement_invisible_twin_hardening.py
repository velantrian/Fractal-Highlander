"""Settlement invisible-twin hardening: blank glyphs must not lift a pause.

Probed: "owner" + U+E000 (Co) / U+FDD0 (Cn) / U+2800 braille blank /
U+FFFC / U+115F Hangul filler minted a visually identical twin key,
group and episode uuid beside the real attempt; an invisible-only
decided_by attested a decider nobody can read and an 8-char invisible
evidence_ref passed the length gate; NFD/fullwidth/NBSP label spellings
audited as a second decider; decision_hash accepted any kind/outcome
and invisible-twin key/group, so a stored forged audit recomputed to
its own hash in explain_settlement. All must refuse before any driver
call, while real names/references keep passing.
"""
import pytest

from core.settlement import (
    cancel_pending_settlement, decision_hash, explain_settlement,
    settle_unsettled_write,
)

# Co, Cn (noncharacters), braille blank, object replacement, Hangul
# fillers, halfwidth filler, CGJ, Khmer inherent vowels.
INVISIBLES = ["\ue000", "\ufdd0", "\ufffe", "\u2800", "\ufffc", "\u3164",
              "\u115f", "\u1160", "\uffa0", "\u034f", "\u17b4", "\u17b5"]


class _Driver:
    def __init__(self):
        self.calls = []

    async def execute_query(self, cypher, **params):
        self.calls.append(params)

        class R:
            records = []
        return R()


class _G:
    def __init__(self):
        self.driver = _Driver()


BASE = dict(kind="ingest", key="k1", group_id="g1", outcome="no_write",
            decided_by="alice", basis_kind="operator_attestation",
            evidence_ref="ref-12345")


@pytest.mark.parametrize("ch", INVISIBLES)
@pytest.mark.parametrize("field", ["key", "group_id", "decided_by",
                                   "evidence_ref", "basis_kind"])
@pytest.mark.asyncio
async def test_invisible_suffix_refused_before_driver(ch, field):
    g = _G()
    patch = {field: BASE[field] + ch}
    r = await settle_unsettled_write(g, **{**BASE, **patch})
    assert r["settled"] is False
    assert g.driver.calls == []


@pytest.mark.parametrize("ch", INVISIBLES)
@pytest.mark.asyncio
async def test_invisible_only_decider_and_evidence_refused(ch):
    # 8 invisible chars used to pass the evidence_ref length gate too.
    for patch in ({"decided_by": ch * 3}, {"evidence_ref": ch * 8},
                  {"key": ch}, {"group_id": ch}):
        g = _G()
        r = await settle_unsettled_write(g, **{**BASE, **patch})
        assert r["settled"] is False
        assert g.driver.calls == []


@pytest.mark.parametrize("patch", [
    {"decided_by": "cafe\u0301"},          # NFD twin of café
    {"decided_by": "\uff41lice"},          # fullwidth twin of alice
    {"decided_by": "alice\u00a0smith"},    # NBSP twin of a space
    {"evidence_ref": "ref\u300012345"},    # ideographic-space twin
    {"decided_by": "\u0301"},              # combining mark alone
    {"episode_uuids": ["u1\ue000"]},       # invisible-twin episode uuid
    {"outcome": "contained", "episode_uuids": ["\u2800"]},
])
@pytest.mark.asyncio
async def test_label_and_uuid_twins_refused_before_driver(patch):
    g = _G()
    r = await settle_unsettled_write(g, **{**BASE, **patch})
    assert r["settled"] is False
    assert g.driver.calls == []


@pytest.mark.parametrize("ch", INVISIBLES)
@pytest.mark.asyncio
async def test_cancel_and_explain_invisible_refused(ch):
    g = _G()
    r = await cancel_pending_settlement(g, kind="chat", key="k1",
                                        cancelled_by="alice" + ch)
    assert r["settled"] is False
    assert g.driver.calls == []
    out = await explain_settlement(g, kind="chat", key="k1" + ch)
    assert out["refused"] == "bad_request"
    assert g.driver.calls == []


@pytest.mark.parametrize("args", [
    ("chat", "k\ue000", "g", "no_write", "alice", None, None, []),
    ("chat", "k", "g\ue000", "no_write", "alice", None, None, []),
    ("evil", "k", "g", "no_write", "alice", None, None, []),
    ("chat", "k", "g", "evil", "alice", None, None, []),
    ("chat", "k", "g", "no_write", "alice", "basis\ue000", None, []),
    ("chat", "k", "g", "no_write", "\ue000" * 3, None, None, []),
    ("chat", "k", "g", "no_write", "cafe\u0301", None, None, []),
])
def test_decision_hash_refuses_forged_fields(args):
    with pytest.raises(ValueError):
        decision_hash(*args)


def test_decision_hash_legit_labels_still_hash():
    # Real deciders/references (Cyrillic, emoji, URL, padding repeat)
    # are not collateral damage of the twin refusal.
    a = decision_hash("chat", "k", "g", "no_write", "Велан 🌿",
                      "operator_attestation",
                      "ref: https://x.y/z?a=1", [])
    b = decision_hash("chat", "k", "g", "no_write", " Велан 🌿 ",
                      "operator_attestation",
                      "ref: https://x.y/z?a=1", [])
    assert a == b
    assert decision_hash("ingest", "k1", "g1", "contained", "café",
                         None, None, ["u1"])
