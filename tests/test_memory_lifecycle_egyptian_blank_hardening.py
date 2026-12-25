"""Egyptian blank / null notehead / Khitan filler hardening (2026-12-16).

Centre text_utils already treats U+13441/U+13442 (Lo), U+1D159 (So)
as blanks and U+13440/U+13447-U+13455/U+16FE4 (Mn) as format glue,
but memory_lifecycle kept a local blank set without them: a blank-only
uuid attested PROMOTE_CANDIDATE, "велан"+blank minted a twin candidate,
a blank-only query read substantive, and "при<khitan>вет" missed the
trivial-turn fast path. Lost signs / real hieroglyphs / real noteheads
stay visible and distinct.
"""

import pytest

from core.memory_lifecycle import plan_consolidation, should_recall
from tests.support.egyptian import LOST_SIGN

BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
MODIFIERS = ["\U00013440", "\U00013447", "\U00013455", "\U00016fe4"]
SIGNALS = {
    "relevance": 1, "frequency": 1, "query_diversity": 1,
    "recency": 1, "consolidation": 1, "conceptual_richness": 1,
}


def _candidate(uuid):
    return {
        "uuid": uuid, "origin_class": "owner",
        "recall_count": 9, "unique_queries": 9, "signals": dict(SIGNALS),
    }


def _decision(uuid):
    return plan_consolidation([_candidate(uuid)])["candidates"][0]


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_only_uuid_never_promotes(blank):
    result = _decision(blank)
    assert result["explanation"]["decision"] == "KEEP_EPISODIC"


@pytest.mark.parametrize("blank", BLANKS)
@pytest.mark.parametrize("uuid", ["велан{0}", "{0}велан", "ве{0}лан"])
def test_blank_twin_uuid_refused(blank, uuid):
    result = _decision(uuid.format(blank))
    assert result["explanation"]["decision"] == "KEEP_EPISODIC"


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_only_query_is_empty(blank):
    assert should_recall(blank) == (False, "empty query")
    assert should_recall(blank * 5000) == (False, "empty query")


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_reads_as_word_gap_in_trivial_turn(blank):
    assert should_recall("привет" + blank)[0] is False
    assert should_recall("thank" + blank + "you")[0] is False


@pytest.mark.parametrize("modifier", MODIFIERS)
def test_modifier_joins_trivial_turn(modifier):
    assert should_recall("при" + modifier + "вет")[0] is False
    assert should_recall(modifier) == (False, "empty query")
    assert should_recall(modifier * 5000) == (False, "empty query")


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_not_echoed_in_rejections(blank):
    rejected = plan_consolidation([{"uuid": "a b" + blank}])["candidates"][0]
    assert rejected["uuid"] is None
    unknown = plan_consolidation(
        [{**_candidate("acc"), "signals": {"x" + blank: 1}}]
    )["candidates"][0]
    assert blank not in unknown["explanation"]["blockers"][0]


@pytest.mark.parametrize("visible", ["\U00013080", LOST_SIGN, "\U0001d158", "велан"])
def test_visible_neighbours_stay_valid(visible):
    assert _decision(visible)["explanation"]["decision"] == "PROMOTE_CANDIDATE"
    assert should_recall(visible)[0] is True
