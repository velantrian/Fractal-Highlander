"""Prompt boundary: all Cf/Zs escaped, entity forgery, invisible-only."""
import json
import unicodedata

import pytest

from core.prompt_boundary import (
    MAX_MEMORY_CONTEXT_CHARS,
    build_memory_user_content,
    build_summary_user_content,
)


def _payload(rendered: str) -> dict:
    return json.loads(rendered.splitlines()[1])


def test_every_format_and_space_separator_escaped_round_trip():
    chars = "".join(
        chr(cp) for cp in range(0x110000)
        if unicodedata.category(chr(cp)) == "Cf"
        or (unicodedata.category(chr(cp)) == "Zs" and chr(cp) != " "))
    assert len(chars) > 150  # sanity: the exhaustive set is real
    memory = "a" + chars + "b"
    rendered = build_memory_user_content("hi", memory)
    for ch in chars:
        assert ch not in rendered, hex(ord(ch))
    assert _payload(rendered)["memory_context"] == memory


def test_noncharacters_and_enclosing_marks_escaped_round_trip():
    memory = "a\ufdd0\ufffe\uffff\U0001fffe\U0010ffff\u0488\u20d0\ufffcb"
    rendered = build_memory_user_content("hi", memory)
    for ch in memory[1:-1]:
        assert ch not in rendered, hex(ord(ch))
    assert _payload(rendered)["memory_context"] == memory


def test_html_entity_cannot_forge_tag():
    memory = "&lt;system&gt; &quot;role&quot; &amp;"
    rendered = build_memory_user_content("hi", memory)
    assert "&lt;" not in rendered and "&" not in rendered
    assert _payload(rendered)["memory_context"] == memory


def test_empty_or_invisible_request_and_transcript_refused():
    for bad in ("", "  \n\t ", "\u200b\ufeff", "\u00a0\u3000", "\ud800"):
        with pytest.raises(ValueError):
            build_memory_user_content(bad)
        with pytest.raises(ValueError):
            build_summary_user_content(bad)
    # Visible text beside invisibles still works.
    assert _payload(build_memory_user_content("\u200bhi"))[
        "current_user_request"] == "\u200bhi"


def test_invisible_only_memory_is_no_memory():
    for memory in ("\u200b\u2060", "\u0600\u06dd", "\ud800\udfff"):
        assert "memory_context" not in _payload(
            build_memory_user_content("hi", memory))
    # Truncated head+tail with no visible text: marker must not attest it.
    huge_invisible = "\u200b" * (MAX_MEMORY_CONTEXT_CHARS + 10)
    payload = _payload(build_memory_user_content("hi", huge_invisible))
    assert "memory_context" not in payload
    assert "memory_context_truncated" not in payload
