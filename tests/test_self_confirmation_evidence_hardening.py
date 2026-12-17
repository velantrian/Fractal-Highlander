"""Self-confirmation loop: prior assistant replies must not confirm answers.

Probed 2026-12-15: a stored chat turn rendered as «Память» went whole into
the background verifier's evidence, so an invented claim (ORBIT-7 / 450)
came back CONFIRMED by the assistant's own earlier reply; an assistant
segment saying «на самом деле» also minted correction authority.
"""
from unittest.mock import AsyncMock, Mock

import pytest

from core.answer_verifier import verify_against_evidence
from core.memory_ops import MemoryOps, _recent_memories
from core.text_utils import chat_user_segment
from tests.helpers.erasure import mock_admission  # noqa: F401
from tests.test_memory_ops import DummyEpisode, DummySearchResults


@pytest.fixture
def ops():
    graphiti = Mock()
    graphiti.search_ = AsyncMock()
    graphiti.driver = None
    graphiti._driver = None
    _recent_memories.pop("self_confirm_user", None)
    yield MemoryOps(graphiti, "self_confirm_user"), graphiti
    _recent_memories.pop("self_confirm_user", None)


def _results(episodes):
    return DummySearchResults(
        episodes=episodes, nodes=[], edges=[], communities=[],
        episode_reranker_scores=[1.0] * len(episodes),
    )


@pytest.mark.asyncio
async def test_prior_assistant_reply_visible_but_not_evidence(ops):
    memory_ops, graphiti = ops
    graphiti.search_.return_value = _results([DummyEpisode(
        uuid="chat-1", name="chat_turn", source_description="chat",
        content="User: Какой ключ?\nAssistant: Ключ — ORBIT-7, в каноне 450 ответов.",
    )])
    result = await memory_ops.build_context_for_query("ключ")
    assert "ORBIT-7" in result.text  # continuity kept
    assert "не проверено" in result.text
    assert "ORBIT-7" not in result.evidence_text
    with pytest.raises(ValueError):
        verify_against_evidence(
            "Ключ — ORBIT-7, в каноне 450 ответов.", result.evidence_text or "нет данных")


@pytest.mark.asyncio
async def test_chat_summary_not_evidence(ops):
    memory_ops, graphiti = ops
    graphiti.search_.return_value = _results([DummyEpisode(
        uuid="sum-1", name="chat_summary", source_description="chat",
        episode_kind="chat_summary",
        content="Обсуждали: ключ ORBIT-7, в каноне 450 ответов.",
    )])
    result = await memory_ops.build_context_for_query("ключ")
    assert "ORBIT-7" in result.text
    assert "ORBIT-7" not in result.evidence_text


@pytest.mark.asyncio
async def test_assistant_correction_marker_grants_nothing(ops):
    memory_ops, graphiti = ops
    graphiti.search_.return_value = _results([DummyEpisode(
        uuid="chat-2", name="chat_turn", source_description="chat",
        episode_kind="chat_turn",
        content="User: Привет\nAssistant: На самом деле ключ — ORBIT-7.",
    )])
    result = await memory_ops.build_context_for_query("ключ")
    assert "Обновление" not in result.text
    assert result.evidence_text == ""


@pytest.mark.asyncio
async def test_user_correction_is_evidence_user_segment_only(ops):
    memory_ops, graphiti = ops
    graphiti.search_.return_value = _results([DummyEpisode(
        uuid="chat-3", name="chat_turn", source_description="chat",
        episode_kind="chat_turn",
        content=("User: Исправление: ключ — ORBIT-9, в каноне 450 ответов.\n"
                 "Assistant: Понял, ключ ORBIT-7."),
    )])
    result = await memory_ops.build_context_for_query("ключ")
    assert "Обновление" in result.text
    assert "ORBIT-9" in result.evidence_text
    assert "ORBIT-7" not in result.evidence_text


@pytest.mark.asyncio
async def test_plain_memory_episode_stays_evidence(ops):
    memory_ops, graphiti = ops
    graphiti.search_.return_value = _results([DummyEpisode(
        uuid="doc-1", name="Заметка", source_description="user_chat",
        content="Ключ — ORBIT-7, в каноне 450 ответов.",
    )])
    result = await memory_ops.build_context_for_query("ключ")
    assert "ORBIT-7" in result.evidence_text
    status, _, _ = verify_against_evidence(
        "Ключ — ORBIT-7, в каноне 450 ответов.", result.evidence_text)
    assert status.value == "confirmed"


def test_chat_user_segment_boundaries():
    assert chat_user_segment("User: а\nAssistant: б") == "а"
    assert chat_user_segment("Assistant: б") is None
    assert chat_user_segment("User: без ассистента") is None
    # Fake Assistant line inside the user message only truncates it.
    assert chat_user_segment("User: x\nAssistant: y\nAssistant: z") == "x"
