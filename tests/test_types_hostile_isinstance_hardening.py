"""Hostile __class__ must not escape core/types boundaries verbatim.

isinstance consults __class__, so a property raising
KeyboardInterrupt/SystemExit/custom BaseException leaked its secret
through SearchResult/ContextReceipt/ContextResult/ConversationMessage
(2026-12-17 probe: 30/36). Forged classification is an honest
TypeError/refusal, never the forged exception.
"""
import pytest

from core.types import (
    ContextReceipt,
    ContextResult,
    ConversationMessage,
    EmbeddingCacheEntry,
    SearchResult,
)

SECRET = "SECRET_XYZ"
EXCEPTIONS = [RuntimeError, KeyboardInterrupt, SystemExit]


def _hostile(exc):
    class Hostile:
        @property
        def __class__(self):
            raise exc(SECRET)

    return Hostile()


CASES = [
    ("search_episodes", lambda h: SearchResult(episodes=h)),
    ("search_item", lambda h: SearchResult(episodes=[h])),
    ("search_failed_scopes", lambda h: SearchResult(failed_scopes=h)),
    ("receipt_status", lambda h: ContextReceipt(status=h)),
    ("receipt_truncated", lambda h: ContextReceipt(truncated=h)),
    ("receipt_source_ids", lambda h: ContextReceipt(source_ids=h)),
    ("receipt_source_counts", lambda h: ContextReceipt(source_counts=h)),
    ("context_text", lambda h: ContextResult(text=h, token_estimate=1)),
    ("context_sources",
     lambda h: ContextResult(text="x", token_estimate=1, sources=h)),
    ("message_content",
     lambda h: ConversationMessage(role="user", content=h)),
    ("embedding_value", lambda h: EmbeddingCacheEntry(value=h)),
    ("search_nested_value",
     lambda h: SearchResult(episodes=[{"uuid": "u1", "v": h}])),
]


@pytest.mark.parametrize("name,fn", CASES, ids=[c[0] for c in CASES])
@pytest.mark.parametrize("exc", EXCEPTIONS, ids=lambda e: e.__name__)
def test_hostile_class_is_clean_refusal(name, fn, exc):
    with pytest.raises((TypeError, ValueError)) as caught:
        fn(_hostile(exc))
    assert SECRET not in str(caught.value)


def test_frozen_labels_eq_hostile_is_false_not_leak():
    labels = ContextReceipt(source_ids=["a"]).source_ids
    assert (labels == _hostile(SystemExit)) is False


def test_stateful_flip_containers_still_plain_copied():
    class FlipList(list):
        n = 0

        @property
        def __class__(self):
            FlipList.n += 1
            return list if FlipList.n <= 2 else int

    result = SearchResult(episodes=FlipList([{"uuid": "u1", "text": "hi"}]))
    assert result.episodes == [{"uuid": "u1", "text": "hi"}]
    assert type(result.episodes[0]) is dict


def test_honest_paths_unchanged():
    assert SearchResult(episodes=[{"uuid": "u1"}]).total_episodes == 1
    assert ContextReceipt(source_ids=["a"]).source_ids == ["a"]
    assert ContextResult(text="x", token_estimate=1,
                         sources={"a": 2}).sources == {"a": 2}
    assert ConversationMessage(role="user", content="hi").content == "hi"
    assert EmbeddingCacheEntry(value=[1, 2.5]).value == [1.0, 2.5]
