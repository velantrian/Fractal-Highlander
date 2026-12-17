"""Carrier fail-soft parity + llm_summarize item-cap truncation truth.

2026-12-16: ContextResult.sources copied keys/values verbatim (hostile
key hooks, twin partitions, values crashing sum/json/repr before the
strict receipt could help); SearchResult attested twin uuid/group_id
rows that ranking placed above the real row; memory_ops._stored_id
rendered slash/space ids the receipt refuses. Separately,
llm_summarize silently dropped facts past 10_000 while attesting
"truncated":false to the model.
"""
import asyncio
import json

import pytest

from core import llm
from core.memory_ops import _stored_id
from core.types import ContextResult, SearchResult

BLANK = "\u2800"


class _EvilStr(str):
    def __hash__(self):
        return hash("episodes")

    def __eq__(self, other):
        return True


def test_sources_sanitised_inert_fail_soft():
    ctx = ContextResult(
        text="x", token_estimate=1,
        sources={"episodes" + BLANK: 9, "ｅｐｉｓｏｄｅｓ": 7,
                 " episodes ": 5, "episodes": 3, 42: "many",
                 None: None, "edges": True, "communities": float("nan"),
                 "neg": -5, "huge": 10**5000, "x" * 100: 1})
    assert ctx.sources == {"episodes": 3, "edges": 0, "communities": 0,
                           "neg": 0, "huge": 0}
    assert sum(ctx.sources.values()) == 3
    json.dumps(ctx.sources)
    repr(ctx)


def test_sources_hostile_key_rebuilt_plain():
    ctx = ContextResult(text="x", token_estimate=1,
                        sources={_EvilStr("zzz"): 9})
    (key,) = ctx.sources
    assert type(key) is str and key == "zzz"
    assert ctx.sources == {"zzz": 9}
    # The carrier no longer answers lying equality downstream.
    assert ctx.sources.get("episodes") is None


def test_sources_honest_counts_preserved():
    ctx = ContextResult(
        text="x", token_estimate=1,
        sources={"episodes": 1, "entities": 0, "edges": 2,
                 "communities": 0})
    assert ctx.sources == {"episodes": 1, "entities": 0, "edges": 2,
                           "communities": 0}


def test_search_twin_identity_items_dropped_totals_honest():
    result = SearchResult(episodes=[
        {"uuid": "u1" + BLANK, "group_id": "personal", "score": 1.0},
        {"uuid": "u1", "group_id": "personal" + BLANK, "score": 0.9},
        {"uuid": "ｕ１", "group_id": "personal", "score": 0.8},
        {"uuid": 42, "score": 0.7},
        {"uuid": {"x": 1}, "score": 0.6},
        {"uuid": "ep/1", "score": 0.5},
        {"uuid": "ep 1", "score": 0.4},
        {"uuid": "", "score": 0.3},
        {"uuid": None, "score": 0.2},
        {"uuid": "u1", "group_id": "personal", "score": 0.1},
    ])
    assert [e["uuid"] for e in result.episodes] == ["u1"]
    assert result.total_episodes == 1


def test_search_honest_partial_rows_preserved():
    result = SearchResult(
        episodes=[{"uuid": "a"}, {"name": "no uuid yet"},
                  {"uuid": "chat:0123abcd", "group_id": "память memory",
                   "primary_source": True, "nested": {"x": 1}}],
        entities=[{"uuid": "café", "group_id": "personal"}])
    assert len(result.episodes) == 3
    assert result.episodes[2]["primary_source"] is True
    assert result.total_episodes == 3 and result.total_entities == 1


def test_search_tuple_not_a_smuggling_lane():
    assert isinstance(
        SearchResult(episodes=({"uuid": "a"},)).episodes, tuple)
    with pytest.raises((TypeError, ValueError)):
        SearchResult(episodes=({"uuid": "u1" + BLANK},))
    with pytest.raises(TypeError):
        SearchResult(episodes=("junk",))


def test_stored_id_slash_space_parity():
    assert _stored_id("ep/1") is None
    assert _stored_id("ep 1") is None
    assert _stored_id("ep\t1") is None
    assert _stored_id("chat:0123abcd") == "chat:0123abcd"
    assert _stored_id("велан") == "велан"


class _FakeClient:
    def __init__(self):
        self.prompt = None
        outer = self

        class _Completions:
            async def create(self, **kw):
                outer.prompt = kw["messages"][1]["content"]

                class _Msg:
                    content = "ok"

                class _Choice:
                    finish_reason = "stop"
                    message = _Msg()

                class _Resp:
                    choices = [_Choice()]

                return _Resp()

        class _Chat:
            completions = _Completions()

        self.chat = _Chat()


def _summarize(facts):
    client = _FakeClient()
    asyncio.run(llm.llm_summarize(facts, client=client))
    return client.prompt


def test_llm_summarize_item_cap_sets_truncated():
    prompt = _summarize(["a"] * 10_000)
    assert '"truncated":false' in prompt
    prompt = _summarize(["a"] * 10_000 + ["ZZZUNIQUE"])
    assert "ZZZUNIQUE" not in prompt
    assert '"truncated":true' in prompt
    prompt = _summarize(["a"] * 10_000 + ["ZZZUNIQUE"] * 10_000)
    assert '"truncated":true' in prompt


def test_llm_summarize_blanks_plus_unexamined_tail_truthful():
    with pytest.raises(ValueError, match="remainder unexamined"):
        _summarize([" "] * 10_000 + ["real fact"])
    with pytest.raises(ValueError, match="no non-empty facts"):
        _summarize([" ", ""])


def test_llm_summarize_small_input_unchanged():
    prompt = _summarize(["fact one", "fact two"])
    assert '"truncated":false' in prompt
    assert "fact one" in prompt
