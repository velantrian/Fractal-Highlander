"""Visible-base hardening for core/memory_lifecycle.py (2026-12-16).

Mc viramas were already refused in candidate uuids via
is_mixed_script_identifier, but punctuation/currency-only ids
("...", "$"), blank glyphs (U+2800, U+FFFC) and private-use twins
("acc" + U+E000) still attested a promotable candidate identity a
reader cannot inspect.  The same invisible glyphs survived verbatim
in rejected-uuid / unknown-field echoes, and a virama- or Cf-split
trivial turn ("при<virama>вет") missed the fast no-recall path.
"""

import pytest

from core.memory_lifecycle import plan_consolidation, should_recall

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]
SIGNALS = {key: 1 for key in (
    "relevance", "frequency", "query_diversity", "recency",
    "consolidation", "conceptual_richness")}


def _candidate(uuid):
    return {"uuid": uuid, "origin_class": "owner", "recall_count": 9,
            "unique_queries": 9, "signals": SIGNALS}


def _decision(uuid):
    plan = plan_consolidation([_candidate(uuid)])
    return plan["candidates"][0]["explanation"]


@pytest.mark.parametrize("uuid", [
    "...", "---", "___", "***", "$", "€", "£", "^", "`", "+", "=",
    "|", "~", "\u093e", "\u093f", "\u2800", "\ufffc", "\ue000",
    "\u0378", "\ufdd0",
])
def test_phantom_uuid_never_promotes(uuid):
    explanation = _decision(uuid)
    assert explanation["decision"] == "KEEP_EPISODIC"
    assert "canonical identifier" in explanation["blockers"][0]


@pytest.mark.parametrize("suffix", ["\u2800", "\ufffc", "\ue000", "\u0378"])
def test_invisible_suffix_mints_no_twin_candidate(suffix):
    plan = plan_consolidation([_candidate("acc"), _candidate("acc" + suffix)])
    decisions = [c["explanation"]["decision"] for c in plan["candidates"]]
    assert decisions == ["PROMOTE_CANDIDATE", "KEEP_EPISODIC"]


@pytest.mark.parametrize("uuid", [
    "acc", "Велан", "42", "$100", "☀", "का", "u-1",
])
def test_honest_uuid_still_promotes(uuid):
    assert _decision(uuid)["decision"] == "PROMOTE_CANDIDATE"


@pytest.mark.parametrize("uuid", [
    "acc \ua9c0", "acc \u2800", "acc \ue000", "acc \u0378",
])
def test_rejected_uuid_echo_carries_no_invisible_glyph(uuid):
    plan = plan_consolidation([_candidate(uuid)])
    assert plan["candidates"][0]["uuid"] is None


@pytest.mark.parametrize("field", ["x\ua9c0", "x\u2800", "x\ue000"])
def test_unknown_signal_field_echo_is_inert(field):
    plan = plan_consolidation([{"uuid": "acc", "signals": {field: 1}}])
    blocker = plan["candidates"][0]["explanation"]["blockers"][0]
    assert field not in blocker
    assert "x?" in blocker


@pytest.mark.parametrize("glyph", VIRAMAS + ["\u200b", "\ufeff"])
def test_invisible_split_trivial_turn_stays_fast(glyph):
    assert should_recall(f"при{glyph}вет") == (
        False, "trivial conversational turn")
    assert should_recall(f"пом{glyph}ни проект") == (
        True, "explicit memory/history signal")


def test_blank_glyph_only_query_is_empty():
    assert should_recall("\u2800\ufffc") == (False, "empty query")
    assert should_recall("\u2800" * 5000) == (False, "empty query")
