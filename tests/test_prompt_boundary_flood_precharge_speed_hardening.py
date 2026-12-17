"""Prompt boundary: pre-charge every escape flood; one category per char.

Probe 2026-12-17: the rendered-size charger pre-scanned only a few
flood ranges, so a raw-legal 999k ZWSP/BIDI payload was fully rendered
(~6M chars, ~1.0s) before the rendered ceiling refused it -- the
RAM/cost blow-up the ceiling exists to prevent, through the rarer
invisibles. Merging the escape class into the one flood scan costs
~0.4ms on 608k Cyrillic. Separately, invisible-only memory (600k
combining marks / unassigned) paid two unicodedata.category calls
plus a regex match per char (~0.6s) in _has_visible.
"""
import json
import unicodedata

import pytest

import core.prompt_boundary as pb
from core.prompt_boundary import build_memory_user_content, serialize_prompt_payload


@pytest.mark.parametrize("flood", [
    "\u200b" * 999_000,          # ZWSP, BMP escape 6x
    "\u202e" * 999_000,          # bidi override
    "\u00a0" * 999_000,          # NBSP
    "a" + "\ua9c0" * 999_000,    # Mc virama glyph
    "\u2060" * 999_000,          # word joiner
])
def test_invisible_flood_refused_before_rendering(flood, monkeypatch):
    def _no_render(*args, **kwargs):
        raise AssertionError("flood reached json.dumps render")

    monkeypatch.setattr(pb.json, "dumps", _no_render)
    with pytest.raises(ValueError, match="rendered bounds"):
        serialize_prompt_payload({"x": flood})


def test_invisible_flood_memory_degrades_not_refuses_turn():
    rendered = build_memory_user_content("привет", "a" + "\u200b" * 599_990)
    payload = json.loads(rendered.splitlines()[1])
    assert payload["current_user_request"] == "привет"
    assert "memory_context" not in payload
    assert payload["memory_context_truncated"] is True


def test_escapes_below_ceiling_still_round_trip():
    data = {"x": "a\u200bb\u202ec\u00a0d\ua9c0e\u2060f"}
    assert json.loads(serialize_prompt_payload(data)) == data


@pytest.mark.parametrize("filler", ["\u0301", "\u0378", "\u200b", "\x00"])
def test_invisible_only_scan_one_category_per_char(filler, monkeypatch):
    calls = 0
    real = unicodedata.category

    def counting(ch):
        nonlocal calls
        calls += 1
        return real(ch)

    monkeypatch.setattr(pb.unicodedata, "category", counting)
    memory = filler * 50_000
    rendered = build_memory_user_content("hi", memory)
    payload = json.loads(rendered.splitlines()[1])
    assert "memory_context" not in payload  # invisible-only: omitted
    assert calls <= len(memory) + 5


def test_visible_semantics_unchanged():
    # Marks/unassigned/controls alone are not content; a base letter is.
    for text in ("\u0301" * 100, "\u0378" * 100, "\x00" * 100,
                 "\u2800" * 100, "<" * 63):
        with pytest.raises(ValueError, match="visible"):
            build_memory_user_content(text)
    for text in ("a\u0301", "<" * 64, "\u0378" + "<" * 64, "☀", "42"):
        rendered = build_memory_user_content(text)
        payload = json.loads(rendered.splitlines()[1])
        assert payload["current_user_request"] == text
