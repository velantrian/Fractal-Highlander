"""core/types boundary: hostile subclasses, look-alike keys, unbounded scans.

Probed 2026-12-15: a str subclass with lying __eq__ smuggled role="system"
past ConversationMessage, hostile __deepcopy__/__iter__/strip hooks crashed
the central types, padded/control source_counts keys were attested verbatim,
200k source_ids and a 5M-char reason were scanned whole, and a 5000-digit
count was attested only to crash repr/json downstream.
"""
import time

import pytest

from core.types import (
    ContextReceipt,
    ConversationMessage,
    EmbeddingCacheEntry,
    SearchResult,
)


class _HostileStr(str):
    def strip(self):  # noqa: D102
        raise RuntimeError("boom")


class _HostileList(list):
    def __iter__(self):
        raise RuntimeError("boom")


class _HostileDict(dict):
    def __deepcopy__(self, memo):
        raise RuntimeError("boom")


def test_role_cannot_be_smuggled_by_lying_eq():
    role = type("R", (str,), {"__eq__": lambda s, o: True})("system")
    with pytest.raises(ValueError):
        ConversationMessage(role=role, content="x")
    assert ConversationMessage(role="user", content="hi\ud800").content == "hi\ufffd"


def test_hostile_subclass_hooks_do_not_run():
    assert ContextReceipt(source_ids=_HostileList(["a"])).source_ids == ["a"]
    assert ContextReceipt(source_ids=[_HostileStr("a")]).source_ids == ["a"]
    assert ContextReceipt(query_sha256=_HostileStr("a" * 64)).query_sha256 == "a" * 64
    assert SearchResult(episodes=[_HostileDict(uuid="1")]).episodes == [{"uuid": "1"}]


def test_counts_keys_exact_and_bounded():
    for bad in ({" a": 1}, {"a": 1, " a": 2}, {"b\nc": 3}, {"x" * 100: 1},
                {"a": 10**5000}, {"a": True}):
        with pytest.raises((TypeError, ValueError)):
            ContextReceipt(source_counts=bad)
    assert ContextReceipt(source_counts={"episodes": 2}).source_counts == {"episodes": 2}


def test_labels_bounded_and_no_line_separators():
    with pytest.raises(ValueError):
        ContextReceipt(source_ids=["a\u2028b"])
    with pytest.raises(ValueError):
        ContextReceipt(source_ids=["x" * 200_000])
    with pytest.raises(ValueError):
        ContextReceipt(source_ids=[f"id{i}" for i in range(20_000)])


def test_reason_scan_is_bounded():
    start = time.monotonic()
    receipt = ContextReceipt(reason="x " * 2_500_000)
    assert len(receipt.reason) == 2000
    assert time.monotonic() - start < 0.5


def test_search_items_plain_bounded_and_owned():
    with pytest.raises(TypeError):
        SearchResult(episodes=["not-a-dict"])
    with pytest.raises(ValueError):
        SearchResult(total_episodes=10**5000)
    episodes = [{"uuid": "a", "nested": {"x": 1}}]
    result = SearchResult(episodes=episodes)
    episodes[0]["nested"]["x"] = 2
    assert result.episodes == [{"uuid": "a", "nested": {"x": 1}}]
    # Tuple contract for apply_mode_weights is preserved.
    assert isinstance(SearchResult(episodes=({"uuid": "a"},)).episodes, tuple)


def test_embedding_huge_int_is_value_error_not_overflow():
    with pytest.raises(ValueError):
        EmbeddingCacheEntry(value=[10**400])
    assert EmbeddingCacheEntry(value=[1, 0.5]).value == [1.0, 0.5]


def test_conversation_content_fast_path_keeps_text():
    content = "x" * 1_000_000
    assert ConversationMessage(role="assistant", content=content).content == content
