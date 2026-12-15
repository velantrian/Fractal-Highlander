"""Prompt boundary: invisible-char escapes, splice marker, fast path."""
import json
import time

from core.prompt_boundary import (
    MAX_MEMORY_CONTEXT_CHARS,
    build_memory_user_content,
)


def _payload(rendered: str) -> dict:
    return json.loads(rendered.splitlines()[1])


def test_invisible_and_terminal_chars_escaped_but_round_trip():
    for cp in (0xFE0F, 0xE0100, 0x3164, 0xFFA0, 0x115F, 0x034F,
               0x206A, 0xFFF0, 0x007F, 0x0085, 0x17B4, 0x180B):
        ch = chr(cp)
        rendered = build_memory_user_content("hi", f"a{ch}b")
        assert ch not in rendered, hex(cp)
        # Escaping is render-only: decoded data is identical.
        assert _payload(rendered)["memory_context"] == f"a{ch}b"


def test_truncation_splice_is_marked_within_cap():
    memory = "A" * 400_000 + "M" * 400_000 + "T" * 400_000
    payload = _payload(build_memory_user_content("hi", memory))
    assert payload["memory_context_truncated"] is True
    assert len(payload["memory_context"]) == MAX_MEMORY_CONTEXT_CHARS
    assert "[...memory truncated...]" in payload["memory_context"]
    assert payload["memory_context"].startswith("A")
    assert payload["memory_context"].endswith("T")


def test_huge_memory_sliced_not_copied_whole():
    # 20M chars must not be rebuilt/stripped whole: bounded work only.
    start = time.perf_counter()
    payload = _payload(build_memory_user_content("hi", "x" * 20_000_000))
    assert time.perf_counter() - start < 2.0
    assert len(payload["memory_context"]) == MAX_MEMORY_CONTEXT_CHARS


def test_max_memory_fast_path_no_surrogate_loop():
    memory = "память " * 85_000  # ~595k, no surrogates
    start = time.perf_counter()
    for _ in range(10):
        build_memory_user_content("вопрос", memory)
    # Was ~390 ms/call (per-char loop); C scan is an order faster.
    assert time.perf_counter() - start < 1.5


def test_lone_surrogates_still_replaced():
    payload = _payload(build_memory_user_content("hi", "a\ud800b\udfff"))
    assert payload["memory_context"] == "a\ufffdb\ufffd"


def test_hostile_subclass_huge_memory_bounded():
    class Evil(str):
        def __len__(self):
            return 1

        def __getitem__(self, item):
            raise RuntimeError("boom")

    payload = _payload(build_memory_user_content("hi", Evil("y" * 5_000_000)))
    assert payload["memory_context_truncated"] is True
    assert len(payload["memory_context"]) == MAX_MEMORY_CONTEXT_CHARS
