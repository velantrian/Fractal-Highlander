"""Prompt boundary: rendered-size ceiling, not only raw chars.

Probe 2026-12-16: raw caps alone let escaping expand a legal payload
6-12x -- 500k astral tag chars rendered 6.0M chars, a 600k tag-flood
memory rendered 7.2M (~0.8s) -- the RAM/cost blow-up the raw cap
exists to prevent. Rendered size is now charged during the rebuild
(ceiling 2x raw cap, so honest code/HTML still passes), and a
flooded memory degrades to flagged omission instead of refusing
the user's turn.
"""
import json
import time

import pytest

from core.prompt_boundary import (
    _MAX_RENDERED_PAYLOAD_CHARS,
    build_memory_user_content,
    serialize_prompt_payload,
)


def _payload(rendered: str) -> dict:
    return json.loads(rendered.splitlines()[1])


@pytest.mark.parametrize("flood", [
    "<" * 999_990,                    # BMP escape, 6x
    "a" + "\U000e0041" * 499_990,     # astral tag, 12x
    "a" + "\U000f0000" * 499_990,     # astral private use, 12x
    "\x01" * 499_990,                 # C0 control, 6x
    "&" * 499_990,
])
def test_escape_flood_refused_before_rendering(flood):
    start = time.perf_counter()
    with pytest.raises(ValueError, match="rendered bounds"):
        serialize_prompt_payload({"x": flood})
    # Refusal is a prefix scan, not a full 6M render (~0.8s before).
    assert time.perf_counter() - start < 0.5


def test_float_flood_refused_on_rendered_bounds():
    with pytest.raises(ValueError, match="rendered bounds"):
        serialize_prompt_payload([1.7976931348623157e308] * 199_999)


def test_honest_code_and_max_plain_payload_still_pass():
    # A 200k request of pure "<" renders 1.2M: under the 2M ceiling.
    payload = _payload(build_memory_user_content("<" * 200_000))
    assert payload["current_user_request"] == "<" * 200_000
    # Largest honest plain payload (600k memory + 200k request).
    rendered = serialize_prompt_payload(
        {"x": "A" * 600_000, "y": "B" * 200_000})
    assert len(rendered) < _MAX_RENDERED_PAYLOAD_CHARS
    # Escapes below the ceiling round-trip identically.
    data = {"html": "<b>&amp;</b>", "tag": "a\U000e0041b",
            "ctl": "a\x01b", "q": 'a"b\\c\nd'}
    assert json.loads(serialize_prompt_payload(data)) == data


def test_flooded_memory_degrades_not_refuses_turn():
    rendered = build_memory_user_content(
        "привет", "a" + "\U000e0041" * 599_990)
    payload = _payload(rendered)
    assert payload["current_user_request"] == "привет"
    assert "memory_context" not in payload
    assert payload["memory_context_truncated"] is True
    assert len(rendered) < 1_000


def test_rendered_ceiling_is_hard():
    for payload in ({"x": "<" * 400_000}, ["<" * 1_000] * 400,
                    {"<" * 400_000: 1}):
        try:
            rendered = serialize_prompt_payload(payload)
        except ValueError:
            continue
        assert len(rendered) <= _MAX_RENDERED_PAYLOAD_CHARS
