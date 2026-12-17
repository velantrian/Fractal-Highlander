"""Trust-marker padding evasion in memory_ops (probed 2026-12-16).

``episode_kind``/``source_description`` were cut to 512 chars before
``_canon_marker`` and the marker itself refused values over 512, so
``" " * 600 + "chat_turn"`` (or padded source/name) classified as
non-chat: the assistant segment minted correction authority, got the
+0.5 correction boost instead of the chat penalty, and rendered as
«Память». Padding/invisible respelling must not evade at any length;
a genuinely long non-marker stays a non-marker.
"""
from unittest.mock import AsyncMock, Mock

import pytest

import core.memory_ops as mo
from core.memory_ops import MemoryOps, _canon_marker
from tests.helpers.erasure import mock_admission  # noqa: F401

PAD = " " * 600
CONTENT = ("User: the code is 1111\n"
           "Assistant: actually correction the code is 2222")


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _res(episode):
    return _Obj(episodes=[episode], nodes=[], edges=[], communities=[],
                episode_reranker_scores=[0.9], node_reranker_scores=[],
                edge_reranker_scores=[], community_reranker_scores=[])


def _ops(result):
    graphiti = Mock()
    graphiti.search_ = AsyncMock(return_value=result)
    return MemoryOps(graphiti, "owner")


def _episode(**kw):
    data = dict(uuid="ep1", content=CONTENT, name="E", group_id="personal",
                episode_kind="", source_description="x", created_at=None)
    data.update(kw)
    return _Obj(**data)


@pytest.mark.parametrize("value", [
    PAD + "chat_turn",
    "chat_turn" + PAD,
    "\u200b" * 600 + "chat_turn",
    "chat" + " " * 600 + "turn",
    PAD + "CHAT-TURN" + PAD,
    "\u2800" * 600 + "chat_turn",
])
def test_canon_marker_padding_does_not_evade(value):
    assert _canon_marker(value) == "chat_turn"


def test_canon_marker_long_non_marker_stays_non_marker():
    assert _canon_marker("a" * 600 + " chat_turn") != "chat_turn"
    assert _canon_marker("knowledge") == "knowledge"
    assert _canon_marker("") == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("kw", [
    dict(episode_kind=PAD + "chat_turn"),
    dict(source_description=PAD + "chat"),
    dict(name=PAD + "chat_turn"),
])
async def test_padded_chat_marker_stays_chat_derived(kw):
    result = await _ops(_res(_episode(**kw))).search_memory(
        "q", scopes=["personal"])
    item = result.episodes[0]
    assert item["chat_derived"] is True
    # Assistant segment alone cannot mint correction authority.
    assert item["is_correction"] is False


@pytest.mark.asyncio
async def test_honest_episode_unchanged():
    result = await _ops(_res(_episode(
        content="the code is 3333", episode_kind="knowledge",
    ))).search_memory("q", scopes=["personal"])
    item = result.episodes[0]
    assert item["chat_derived"] is False
    assert item["episode_kind"] == "knowledge"
