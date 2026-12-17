"""Ideographic half fill space U+303F is a blank glyph (2026-12-17).

U+303F (So) renders as a half-width gap, but NFKC leaves it alone
and str.split does not treat it as space, so it escaped every blank
registry: "velan<U+303F>memory" fingerprinted apart from "velan
memory", a blank-only text normalised to a non-empty identity,
"это<U+303F>ошибка" evaded correction detection, quality labels
minted "Person<U+303F>", blank-only and "Unknown<U+303F>" breakdown
types, and prompt data rendered the twin raw.  It joins the central
blank class like U+2800: free text reads it as a separator,
collision keys drop it, labels refuse it, prompt rendering escapes
it (json round-trip identical).  Visible CJK neighbours stay legal.
"""
import json

import pytest

from core.prompt_boundary import build_memory_user_content
from core.text_utils import (
    fingerprint, is_correction_text, normalize_entity_name,
    normalize_text, strip_invisible_glyphs,
)
from queries.quality_check import _clean_label, summarize_graph_quality

B = "\u303f"  # ideographic half fill space


def test_half_fill_is_central_blank_glyph():
    assert strip_invisible_glyphs("data" + B + ".txt") == "data.txt"
    assert strip_invisible_glyphs(B * 5) == ""
    assert normalize_text("velan" + B + "memory") == "velan memory"
    assert normalize_text(B) == ""
    assert fingerprint("velan" + B + "memory") == \
        fingerprint("velan memory")


def test_half_fill_does_not_evade_correction_detection():
    assert is_correction_text("это ошибка")
    assert is_correction_text("это" + B + "ошибка")


def test_half_fill_entity_name_folds():
    assert normalize_entity_name("Velan" + B) in (None, "velan")


@pytest.mark.parametrize("label", [
    "Person" + B, B, B * 3, "Unknown" + B, "Per" + B + "son",
])
def test_quality_label_half_fill_refused(label):
    assert _clean_label(label) is None


def test_quality_summary_counts_half_fill_rows_malformed():
    summary = summarize_graph_quality(
        [{"labels": ["Person"], "cnt": 3},
         {"labels": ["Person" + B], "cnt": 2},
         {"labels": [B], "cnt": 1}],
        [{"cnt": 1}])
    assert summary["total_nodes"] == 3
    assert summary["node_breakdown"] == {"Person": 3}
    assert summary["malformed_records"] == 2


def test_prompt_boundary_escapes_half_fill_round_trip():
    memory = "velan" + B + "memory"
    rendered = build_memory_user_content("hi", memory)
    assert B not in rendered
    assert "\\u303f" in rendered
    payload = json.loads(rendered.splitlines()[1])
    assert memory in json.dumps(payload, ensure_ascii=False)


@pytest.mark.parametrize("text", [
    "こんにちは、世界！", "東京は日本の首都です。",
    "カタカナ・ひらがな", "velan memory", "Привет, Велан!",
])
def test_honest_cjk_text_still_normalises(text):
    assert normalize_text(text)
    assert strip_invisible_glyphs(text) == text


def test_honest_quality_labels_still_accepted():
    assert _clean_label("Person") == "Person"
    assert _clean_label("東京") == "東京"
    assert _clean_label("Person\u3000") == "Person"
