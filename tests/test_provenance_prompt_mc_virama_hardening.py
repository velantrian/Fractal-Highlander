"""Mc-virama invisible twins in provenance identities and prompt data.

Provenance/prompt_boundary predated the Mc-virama wave: "velan"+U+A9C0
minted parallel provenance agent/activity/source, and a virama-only or
combining-only field counted as visible prompt text, unescaped.
"""
import json

import pytest

from core.prompt_boundary import build_memory_user_content, build_summary_user_content
from core.provenance import build_provenance_record, provenance_id

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]


@pytest.mark.parametrize("v", VIRAMAS)
def test_provenance_agent_virama_twin_refused(v):
    with pytest.raises(ValueError):
        provenance_id(kind="summary", source_ids=["src1"],
                      activity="synth", agent="velan" + v)


@pytest.mark.parametrize("v", VIRAMAS)
def test_provenance_activity_virama_twin_refused(v):
    with pytest.raises(ValueError):
        provenance_id(kind="summary", source_ids=["src1"],
                      activity="synth" + v, agent="velan")


@pytest.mark.parametrize("v", VIRAMAS)
def test_provenance_source_virama_twin_refused(v):
    with pytest.raises(ValueError):
        provenance_id(kind="summary", source_ids=["src1" + v],
                      activity="synth", agent="velan")


@pytest.mark.parametrize("v", VIRAMAS)
def test_provenance_record_virama_refused(v):
    with pytest.raises(ValueError):
        build_provenance_record(kind="summary", source_ids=["src1"],
                                activity="synth", agent="velan" + v)


def test_provenance_visible_mc_and_honest_still_work():
    # Visible Mc vowel sign U+093E is legitimate, honest ids unchanged.
    assert provenance_id(kind="summary", source_ids=["src1"],
                         activity="synth", agent="velan\u093e")
    assert provenance_id(kind="summary", source_ids=["src1"],
                         activity="synth", agent="velan") == \
        provenance_id(kind="summary", source_ids=["src1"],
                      activity="synth", agent="velan")


@pytest.mark.parametrize("v", VIRAMAS)
def test_prompt_virama_only_not_visible(v):
    with pytest.raises(ValueError):
        build_memory_user_content(v)
    with pytest.raises(ValueError):
        build_summary_user_content("a"[:0] + v)


@pytest.mark.parametrize("s", ["\u0301", "\u093e", "\u20dd", "\ufe0f"])
def test_prompt_combining_only_not_visible(s):
    with pytest.raises(ValueError):
        build_memory_user_content(s)


@pytest.mark.parametrize("v", VIRAMAS)
def test_prompt_virama_escaped_round_trip(v):
    rendered = build_memory_user_content("hello", memory_text="velan" + v + " note")
    assert v not in rendered  # rendered twin is a visible escape
    payload = json.loads(rendered.split("\n", 1)[1])
    assert payload["memory_context"] == "velan" + v + " note"  # data identical


def test_prompt_real_text_with_marks_and_punctuation_ok():
    assert "cafe" in build_memory_user_content("cafe\u0301 ...")
    # Punctuation-only short text is not visible content (probe
    # 2026-12-16, prompt_boundary): it attested a request with nothing
    # in it. A long symbol payload (>=64) is pasted data and passes.
    with pytest.raises(ValueError, match="visible text"):
        build_memory_user_content("...")
    assert build_memory_user_content("." * 64)
