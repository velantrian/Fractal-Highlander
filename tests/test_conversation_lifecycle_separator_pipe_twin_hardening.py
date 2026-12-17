"""Separator/dot/pipe twins in conversation_buffer + memory_lifecycle.

Probed 2026-12-16: conversation_buffer._clean_id never imported the
central IDENTIFIER_SEPARATOR_LOOKALIKES / dot-lookalike /
IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES registries, so "velan\\u2010x"
beside "velan-x", "velan\\u00b7x" beside "velan.x" and "velan\\u00a6x"
beside "velan|x" each minted a parallel buffer partition rendering
as one owner (history split, erasing one left the twin alive), and
twin turn_ids named two turns rendering as one id. memory_lifecycle
already refused separator/dot twins but not pipe/backslash twins, so
"acc|x" and "acc\\u00a6x" both promoted as two candidates.

Entrance refusal (user_id, turn_id, candidate uuid) plus folding in
_identity_key: a twin stored before the guard (or by mutation) still
collides with the honest spelling, so minting beside it fails closed
and clear_user_buffer(honest) removes the legacy twin too. Honest
"velan-x.y'z", "acc|x", "café", "Велан", Catalan "l·l" and okina stay
legal; S/5 and Z/2 stay distinct.
"""

import pytest

import core.conversation_buffer as cb
from core import memory_lifecycle as ml
from core.text_utils import (
    IDENTIFIER_DOT_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
)

# Representative honest/twin pairs, one per separator shape.
CB_TWIN_PAIRS = [
    ("velan-x", "velan\u2010x"),    # hyphen twin
    ("velan_x", "velan\u02cdx"),    # underscore twin (low macron)
    ("velan'x", "velan\u2019x"),    # apostrophe twin
    ("velan,x", "velan\u201ax"),    # comma twin (low-9 quote)
    ('velan"x', "velan\u201cx"),    # double-quote twin
    ("velan-x", "velan\u2212x"),    # minus twin
    ("velan.x", "velan\u00b7x"),    # middle-dot twin
    ("velan.x", "velan\u2027x"),    # hyphenation-point dot twin
    ("acc|x", "acc\u00a6x"),        # broken-bar pipe twin
    ("acc|x", "acc\u2758x"),        # heavy vertical bar pipe twin
    ("acc|x", "acc\u2216x"),        # set-minus backslash twin
    ("acc|x", "acc\u2223x"),        # divides backslash twin
]


@pytest.fixture(autouse=True)
def clean_registry():
    cb._conversation_buffers.clear()
    yield
    cb._conversation_buffers.clear()


# --- conversation_buffer: entrance refusal, registry-wide ----------------

@pytest.mark.parametrize(
    "glyph",
    sorted(IDENTIFIER_SEPARATOR_LOOKALIKES
           | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
           | IDENTIFIER_DOT_LOOKALIKES),
)
def test_conversation_clean_id_refuses_every_registry_twin(glyph):
    # Latin neighbours: every dot glyph is outside its native context.
    assert cb._clean_id(f"velan{glyph}x") is None


@pytest.mark.parametrize("honest,twin", CB_TWIN_PAIRS)
def test_twin_user_id_mint_refused(honest, twin):
    first = cb.get_user_conversation_buffer(honest)
    first.add_message("user", "secret history")
    with pytest.raises(ValueError):
        cb.get_user_conversation_buffer(twin)
    # No parallel partition minted; honest spelling keeps its buffer.
    assert list(cb._conversation_buffers) == [honest]
    assert cb.get_user_conversation_buffer(honest) is first


@pytest.mark.parametrize("honest,twin", CB_TWIN_PAIRS)
def test_twin_turn_id_refused_at_entrance(honest, twin):
    buf = cb.ConversationBuffer()
    with pytest.raises(ValueError):
        buf.add_message("user", "hi", turn_id=twin)
    assert len(buf.buffer) == 0


# --- conversation_buffer: legacy twin folding -----------------------------

@pytest.mark.parametrize("honest,twin", CB_TWIN_PAIRS)
def test_identity_key_folds_twin_onto_honest(honest, twin):
    assert cb._identity_key(twin) == cb._identity_key(honest)


@pytest.mark.parametrize(
    "glyph",
    sorted(IDENTIFIER_SEPARATOR_LOOKALIKES
           | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
           | IDENTIFIER_DOT_LOOKALIKES),
)
def test_identity_key_leaves_no_registry_glyph_unfolded(glyph):
    assert glyph not in cb._identity_key(f"velan{glyph}x")


@pytest.mark.parametrize("honest,twin", CB_TWIN_PAIRS)
def test_clear_honest_removes_legacy_twin(honest, twin):
    first = cb.get_user_conversation_buffer(honest)
    first.add_message("user", "secret history")
    # Simulate a pre-guard / mutated twin entry.
    legacy = cb.ConversationBuffer()
    legacy.add_message("user", "twin history")
    cb._conversation_buffers[twin] = legacy
    assert cb.clear_user_buffer(honest) == 2
    assert cb._conversation_buffers == {}
    assert len(first.buffer) == 0 and len(legacy.buffer) == 0


@pytest.mark.parametrize("honest,twin", CB_TWIN_PAIRS)
def test_legacy_twin_blocks_honest_mint(honest, twin):
    legacy = cb.ConversationBuffer()
    legacy.add_message("user", "twin history")
    cb._conversation_buffers[twin] = legacy
    # Fail closed: never mint beside the twin, never merge onto it.
    with pytest.raises(ValueError):
        cb.get_user_conversation_buffer(honest)
    assert list(cb._conversation_buffers) == [twin]
    # Erasure through the honest spelling still reaches the twin.
    assert cb.clear_user_buffer(honest) == 1
    assert cb._conversation_buffers == {}


# --- conversation_buffer: honest ids stay legal ---------------------------

@pytest.mark.parametrize(
    "user_id",
    ["velan-x.y'z", "acc|x", "café", "Велан", "l\u00b7l",
     "velan\u02bbx", "velan_x", "velan,x", 'velan"x'],
)
def test_honest_user_ids_stay_legal(user_id):
    assert cb._clean_id(user_id) == user_id
    buf = cb.get_user_conversation_buffer(user_id)
    assert cb.get_user_conversation_buffer(user_id) is buf


def test_catalan_dot_is_not_folded_onto_ascii_dot():
    # Native-context orthography (has_identifier_dot_lookalike) is not
    # a twin: "l·l" and "l.l" are distinct owners, both legal.
    assert cb._identity_key("l\u00b7l") != cb._identity_key("l.l")
    assert cb.get_user_conversation_buffer("l\u00b7l") \
        is not cb.get_user_conversation_buffer("l.l")


@pytest.mark.parametrize("pair", [("s5", "55"), ("z2", "22")])
def test_s5_z2_stay_distinct(pair):
    assert cb._identity_key(pair[0]) != cb._identity_key(pair[1])
    assert cb.get_user_conversation_buffer(pair[0]) \
        is not cb.get_user_conversation_buffer(pair[1])


def test_honest_turn_id_pair_and_retry_still_work():
    buf = cb.ConversationBuffer()
    buf.add_message("user", "hi", turn_id="turn-1.x|y'z")
    buf.add_message("assistant", "hello", turn_id="turn-1.x|y'z")
    buf.add_message("user", "hi", turn_id="turn-1.x|y'z")  # retry
    assert len(buf.buffer) == 2


# --- memory_lifecycle: pipe/backslash twins -------------------------------

def _candidate(uuid):
    return {"uuid": uuid, "origin_class": "owner", "recall_count": 9,
            "unique_queries": 9,
            "signals": {k: 1.0 for k in ml.PROMOTION_WEIGHTS}}


def _decisions(plan):
    return [c["explanation"]["decision"] for c in plan["candidates"]]


@pytest.mark.parametrize(
    "glyph", sorted(IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES))
def test_lifecycle_clean_uuid_refuses_pipe_backslash_twins(glyph):
    assert ml._clean_candidate_uuid(f"acc{glyph}x") is None
    assert glyph not in ml._identity_key(f"acc{glyph}x")
    assert ml._identity_key(f"acc{glyph}x") == ml._identity_key("acc|x")


@pytest.mark.parametrize("twin", ["acc\u00a6x", "acc\u2758x",
                                  "acc\u2216x", "acc\u2223x"])
def test_lifecycle_pipe_twin_pair_never_both_promote(twin):
    plan = ml.plan_consolidation([_candidate("acc|x"), _candidate(twin)])
    assert _decisions(plan) == ["PROMOTE_CANDIDATE", "KEEP_EPISODIC"]
    # Reverse order: the twin is refused, the honest id still promotes.
    plan = ml.plan_consolidation([_candidate(twin), _candidate("acc|x")])
    assert _decisions(plan) == ["KEEP_EPISODIC", "PROMOTE_CANDIDATE"]


@pytest.mark.parametrize(
    "uuid", ["acc|x", "acc-1", "ep.1", "velan-x.y'z", "Велан", "l\u00b7l"])
def test_lifecycle_honest_uuids_stay_legal(uuid):
    assert ml._clean_candidate_uuid(uuid) == uuid
    plan = ml.plan_consolidation([_candidate(uuid)])
    assert _decisions(plan) == ["PROMOTE_CANDIDATE"]


@pytest.mark.parametrize("pair", [("s5", "55"), ("z2", "22")])
def test_lifecycle_s5_z2_stay_distinct(pair):
    assert ml._identity_key(pair[0]) != ml._identity_key(pair[1])
    plan = ml.plan_consolidation([_candidate(pair[0]),
                                  _candidate(pair[1])])
    assert _decisions(plan) == ["PROMOTE_CANDIDATE", "PROMOTE_CANDIDATE"]
