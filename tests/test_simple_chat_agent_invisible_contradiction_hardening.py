"""simple_chat_agent: invisible twins + contradictory document attestation.

Probes that failed before (untouched since before the invisible wave;
_clean_episode_uuid/_inert_text knew only Cc/Cf/Cs): braille-blank /
private-use Co / noncharacter Cn / object-replacement / Hangul filler /
CGJ suffixes minted a parallel episode uuid rendering as the honest one
(replayed into finalize/quarantine); NBSP-internal and fullwidth NFKC
spellings passed; invisible-only user message / LLM reply / summary turn /
warning attested phantom content; completeness="complete" beside
failed_chunks=5, added=999 over chunks=2, or zero chunks attested persisted.
"""

import asyncio

import pytest

import simple_chat_agent as sca

BLANKS = ["\u2800", "\ue000", "\ufdd0", "\ufffc", "\u115f", "\u1160",
          "\u034f", "\u17b4", "\u3164", "\uffa0", "\u20dd"]


@pytest.mark.parametrize("glyph", BLANKS)
def test_episode_uuid_invisible_twin_refused(glyph):
    assert sca._clean_episode_uuid("uuid" + glyph) is None
    assert sca._clean_episode_uuid(glyph * 3) is None


def test_episode_uuid_nbsp_and_fullwidth_refused_legit_kept():
    assert sca._clean_episode_uuid("uu\u00a0id") is None
    assert sca._clean_episode_uuid("ｕｕｉｄ") is None
    assert sca._clean_episode_uuid("abc-123") == "abc-123"
    assert sca._clean_episode_uuid("привет-1") == "привет-1"
    assert sca._clean_episode_uuid("café-1") == "café-1"


@pytest.mark.parametrize("glyph", BLANKS)
def test_inert_text_drops_invisible(glyph):
    assert sca._inert_text("kind" + glyph) == "kind"
    assert sca._inert_text(glyph * 3) == ""


def test_inert_text_keeps_emoji_and_cyrillic():
    assert sca._inert_text("любовь ❤️") == "любовь ❤️"


def _doc(**over):
    base = {"completeness": "complete", "chunks": 2, "added": 2,
            "skipped_existing": 0, "skipped_claim_held": 0,
            "unconfirmed_existing": 0, "unconfirmed_writes": 0,
            "failed_chunks": 0, "degraded_chunks": 0}
    base.update(over)
    return base


def test_document_complete_honest_still_persisted():
    assert sca._document_outcome(_doc())["status"] == "persisted"
    assert sca._document_outcome(
        _doc(added=1, skipped_existing=1))["status"] == "persisted"


@pytest.mark.parametrize("over,expected", [
    ({"failed_chunks": 1, "added": 1}, "partial"),
    ({"degraded_chunks": 1}, "partial"),
    ({"unconfirmed_writes": 1, "added": 1}, "unconfirmed"),
    ({"skipped_claim_held": 2, "added": 0}, "unconfirmed"),
    ({"chunks": 0, "added": 0}, "failed"),
    ({"added": 999}, "unknown"),
    ({"failed_chunks": 5}, "unknown"),
    ({"added": 1}, "partial"),
    ({"status": "error"}, "unknown"),
])
def test_document_complete_contradiction_downgraded(over, expected):
    assert sca._document_outcome(_doc(**over))["status"] == expected


def test_document_complete_missing_counters_unknown():
    assert sca._document_outcome({"completeness": "complete"})["status"] == "unknown"


def test_document_invisible_warning_not_phantom_error():
    out = sca._document_outcome(
        {"completeness": "partial", "warnings": ["\u2800\u2800", "\ue000"]})
    assert out["status"] == "partial" and not out["error"]


@pytest.mark.parametrize("glyph", BLANKS)
def test_invisible_only_turn_has_no_side_effects(glyph):
    agent = sca.SimpleChatAgent(None, None)
    reply, _text, context = asyncio.run(agent.answer_core(glyph * 3))
    assert reply and context is None


def test_summary_invisible_only_turns_rejected():
    with pytest.raises(ValueError):
        asyncio.run(sca._generate_chat_summary(
            [{"content": "\u2800\u2800"}, {"content": "\ue000"}]))


def test_combining_only_refused_but_accent_after_base_kept():
    # U+0301 alone renders nothing; after a base it is a visible accent.
    assert sca._clean_episode_uuid("\u0301\u0301") is None
    assert sca._inert_text("\u0301\u0301") == ""
    # decomposed café is NFKC-unstable as an identifier (twin of composed)
    assert sca._clean_episode_uuid("cafe\u0301-1") is None
    assert sca._inert_text("cafe\u0301") == "cafe\u0301"
