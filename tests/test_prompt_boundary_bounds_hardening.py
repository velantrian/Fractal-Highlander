"""Prompt boundary: size ceilings, hostile str subclass, empty memory."""
import json

import pytest

from core.prompt_boundary import (
    MAX_MEMORY_CONTEXT_CHARS,
    MAX_TRANSCRIPT_CHARS,
    MAX_USER_MESSAGE_CHARS,
    build_memory_user_content,
    build_summary_user_content,
)


def _payload(rendered: str) -> dict:
    return json.loads(rendered.splitlines()[1])


def test_oversize_user_request_refused_not_truncated():
    with pytest.raises(ValueError):
        build_memory_user_content("x" * (MAX_USER_MESSAGE_CHARS + 1))
    ok = _payload(build_memory_user_content("x" * MAX_USER_MESSAGE_CHARS))
    assert len(ok["current_user_request"]) == MAX_USER_MESSAGE_CHARS


def test_oversize_memory_truncated_with_unforgeable_flag():
    memory = "H" * 400_000 + "M" * 400_000 + "T" * 400_000
    payload = _payload(build_memory_user_content("hi", memory))
    assert payload["memory_context_truncated"] is True
    assert len(payload["memory_context"]) == MAX_MEMORY_CONTEXT_CHARS
    assert payload["memory_context"].startswith("H")
    assert payload["memory_context"].endswith("T")
    # Normal memory carries no flag and is byte-identical.
    normal = _payload(build_memory_user_content("hi", "fact"))
    assert "memory_context_truncated" not in normal
    assert normal["memory_context"] == "fact"


def test_whitespace_only_memory_is_no_memory():
    assert "memory_context" not in _payload(build_memory_user_content("hi", "  \n\t "))


def test_hostile_str_subclass_cannot_crash_boundary():
    class Evil(str):
        def __iter__(self):
            raise RuntimeError("boom")

        def __len__(self):
            return 1  # lies about size

    payload = _payload(build_memory_user_content(Evil("hello"), Evil("fact")))
    assert payload == {"current_user_request": "hello", "memory_context": "fact"}
    with pytest.raises(ValueError):
        build_memory_user_content(Evil("x" * (MAX_USER_MESSAGE_CHARS + 1)))


def test_oversize_transcript_refused():
    with pytest.raises(ValueError):
        build_summary_user_content("x" * (MAX_TRANSCRIPT_CHARS + 1))
    assert "conversation_transcript" in build_summary_user_content("разговор")
