"""EG-EK hardening: simple_chat_agent outcomes, experience models, core types.

Probes (2026-12-15): malformed Graphiti replies could forge an episode UUID
(123/True/['a']/newline string), exception text with secrets and newlines
flowed into persist outcomes/logs, document counters accepted bool/nan/str,
blank/non-string chat turns reached recall+LLM+persistence, experience
models silently dropped misspelled fields (statuz="failure" recorded a
success), accepted bidi identifiers and post-construction mutation into
status="hacked"/quality_score=nan, ExperienceResult aliased caller dicts,
ContextReceipt carried unbounded newline reasons and bidi status tokens,
CacheEntry.is_expired(1e308) raised OverflowError, and SearchResult aliased
the caller's episode dicts.
"""

import asyncio

import pytest
from pydantic import ValidationError

import simple_chat_agent as sca
from core.types import CacheEntry, ContextReceipt, EmbeddingCacheEntry, SearchResult
from experience.models import (
    ExperienceIngestRequest,
    ExperienceQuery,
    ExperienceResult,
    ToolCallEvent,
    ToolCallProvenance,
)
from layers.l1_consolidation import _episode_text, get_l1_context


# --- EG/EJ: simple_chat_agent -------------------------------------------------

def test_episode_uuid_only_real_inert_strings():
    assert sca._episode_uuid({"uuid": " abc-123 "}) == "abc-123"
    for junk in (123, True, ["a"], "a\nFORGED", "a\u202eb", "  ", "", None, "x" * 300):
        assert sca._episode_uuid({"uuid": junk}) is None


def test_outcome_error_is_one_line_and_redacted():
    out = sca._outcome("failed", None, RuntimeError("api_key=sk-SECRET123\nFORGED log"))
    assert "SECRET123" not in out["error"]
    assert "\n" not in out["error"]
    assert "RuntimeError" in out["error"]


def test_document_outcome_counters_and_warnings_sanitized():
    out = sca._document_outcome({
        "completeness": "partial",
        "warnings": ["chunk failed\nFORGED", 123, None],
        "chunks": True, "added": 3, "failed_chunks": float("nan"),
        "skipped_existing": -1,
    })
    assert out["status"] == "partial"
    assert out["chunks"] == {"added": 3}
    assert "\n" not in out["error"] and "123" not in out["error"]


def test_blank_and_non_string_turns_have_no_side_effects():
    agent = sca.SimpleChatAgent(None, None)  # any memory/LLM use would crash
    for junk in ("", "   ", None, 123, ["hi"]):
        reply, _text, context = asyncio.run(agent.answer_core(junk))
        assert reply and context is None


def test_summary_rejects_junk_turns():
    with pytest.raises(ValueError):
        asyncio.run(sca._generate_chat_summary([123, {"content": 123}]))
    with pytest.raises(ValueError):
        asyncio.run(sca._generate_chat_summary([]))


# --- EH/EJ: experience models --------------------------------------------------

def test_experience_models_forbid_extra_and_mutation():
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(statuz="failure")
    req = ExperienceIngestRequest()
    with pytest.raises(ValidationError):
        req.status = "hacked"
    with pytest.raises(ValidationError):
        req.quality_score = float("nan")
    assert req.status == "success"


def test_experience_identifiers_reject_invisible():
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(run_id="run\nFORGED")
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(task_type="a\u200bb")
    with pytest.raises(ValidationError):
        ToolCallEvent(tool="rm\u202e")
    assert ExperienceIngestRequest(run_id=" run-1 ").run_id == "run-1"
    assert ExperienceQuery(task_type="  ").task_type is None


def test_experience_tag_lists_cleaned_and_caps_enforced():
    prov = ToolCallProvenance(capabilities=["a", "a", " ", "b"])
    assert prov.capabilities == ["a", "b"]
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(duration_ms=10**30)
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(quality_score=10**9)
    with pytest.raises(ValidationError):
        ExperienceQuery(limit=True)
    with pytest.raises(ValidationError):
        ExperienceQuery(limit="5")


def test_experience_result_owns_its_items():
    items = [{"a": [1]}]
    result = ExperienceResult(items=items)
    items[0]["a"].append(2)
    items.append({"b": 1})
    assert result.items == [{"a": [1]}]


# --- EK: core types + L1 --------------------------------------------------------

def test_receipt_reason_and_status_inert():
    receipt = ContextReceipt(reason="recall failed\nFORGED " + "y" * 5000)
    assert "\n" not in receipt.reason and len(receipt.reason) <= 2000
    with pytest.raises(ValueError):
        ContextReceipt(status="OK\u202e")
    with pytest.raises(ValueError):
        ContextReceipt(source_ids=["id\nFORGED"])


def test_cache_ttl_absurd_is_not_a_crash():
    assert CacheEntry(1).is_expired(1e308) is False
    with pytest.raises(ValueError):
        EmbeddingCacheEntry(value=[0.1] * 100_000)
    with pytest.raises(TypeError):
        CacheEntry(1, created_at="yesterday")


def test_search_result_owns_its_dicts():
    episodes = [{"uuid": "a", "nested": {"x": 1}}]
    result = SearchResult(episodes=episodes)
    episodes[0]["uuid"] = "hacked"
    episodes[0]["nested"]["x"] = 2
    assert result.episodes == [{"uuid": "a", "nested": {"x": 1}}]


def test_l1_episode_text_inert_and_query_validated():
    assert "\u202e" not in _episode_text({"content": "hello\u202e\nworld"})
    with pytest.raises(ValueError):
        asyncio.run(get_l1_context(None, "   "))
    with pytest.raises(ValueError):
        asyncio.run(get_l1_context(None, 123))
