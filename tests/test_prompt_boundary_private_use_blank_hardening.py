"""Prompt boundary: braille-blank / private-use / unassigned invisibles.

Braille blank (U+2800) and private-use code points (Co) rendered raw in
the prompt and attested invisible-only requests/memory; unassigned code
points (Cn) attested invisible-only fields too. Escaping is render-only:
json.loads must return the identical data.
"""
import json

import pytest

from core.prompt_boundary import (
    build_memory_user_content,
    build_summary_user_content,
)

BLANK_AND_PRIVATE_USE = (0x2800, 0xE000, 0xF8FF, 0xF0000, 0xFFFFD,
                         0x100000, 0x10FFFD)
UNASSIGNED = (0x0378, 0x0530, 0x2065, 0x2FE0, 0xE01F0)


def _payload(rendered: str) -> dict:
    return json.loads(rendered.splitlines()[1])


@pytest.mark.parametrize("cp", BLANK_AND_PRIVATE_USE)
def test_blank_and_private_use_escaped_but_round_trip(cp):
    ch = chr(cp)
    rendered = build_memory_user_content("hi", f"a{ch}b")
    assert ch not in rendered, hex(cp)
    assert _payload(rendered)["memory_context"] == f"a{ch}b"


@pytest.mark.parametrize("cp", BLANK_AND_PRIVATE_USE + UNASSIGNED)
def test_invisible_only_memory_not_attested(cp):
    payload = _payload(build_memory_user_content("hi", chr(cp) * 5))
    assert "memory_context" not in payload


@pytest.mark.parametrize("cp", BLANK_AND_PRIVATE_USE + UNASSIGNED)
def test_invisible_only_request_refused(cp):
    with pytest.raises(ValueError):
        build_memory_user_content(chr(cp) * 3)


@pytest.mark.parametrize("cp", BLANK_AND_PRIVATE_USE + UNASSIGNED)
def test_invisible_only_transcript_refused(cp):
    with pytest.raises(ValueError):
        build_summary_user_content(chr(cp) * 3)


def test_visible_text_with_private_use_still_kept():
    # Icon-font / private-use data beside real text loses nothing.
    payload = _payload(build_memory_user_content("hi", "метка \ue000 ок"))
    assert payload["memory_context"] == "метка \ue000 ок"


def test_truncated_invisible_head_tail_not_attested():
    memory = "\u2800" * 400_000 + "\ue000" * 400_000
    payload = _payload(build_memory_user_content("hi", memory))
    assert "memory_context" not in payload
