"""Hardening: model family boundaries, owner id, entity schemas, core types."""

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from core.custom_entities import (
    DecisionEntity,
    L3Summary,
    ProjectEntity,
    TeamEntity,
    TechnicalConceptEntity,
)
from core.instance import get_instance_user_id, require_instance_user_id
from core.model_policy import default_model_for_context, is_reasoning_model
from core.types import (
    CacheEntry,
    ContextReceipt,
    ContextResult,
    ConversationMessage,
    EmbeddingCacheEntry,
    SearchResult,
)


def test_reasoning_family_needs_a_boundary_but_keeps_provider_prefix():
    assert is_reasoning_model("gpt-5.6-terra")
    assert is_reasoning_model("openai/gpt-5.6-terra")
    assert is_reasoning_model("azure/o3-mini")
    assert is_reasoning_model("o4")
    assert not is_reasoning_model("gpt-50")
    assert not is_reasoning_model("o10")
    assert not is_reasoning_model("gpt-4o-mini")
    with pytest.raises(TypeError):
        is_reasoning_model(123)
    with pytest.raises(TypeError):
        default_model_for_context(123)


def test_instance_owner_id_is_single_line_and_never_echoed(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan\nadmin")
    with pytest.raises(RuntimeError):
        get_instance_user_id()
    monkeypatch.setenv("FRACTAL_USER_ID", "owner")
    with pytest.raises(PermissionError) as excinfo:
        require_instance_user_id("x\nFORGED LOG LINE")
    assert "FORGED" not in str(excinfo.value)
    with pytest.raises(PermissionError):
        require_instance_user_id(None)
    assert require_instance_user_id("owner") == "owner"


def test_entities_refuse_empty_invented_and_duplicated_facts():
    with pytest.raises(ValidationError):
        ProjectEntity(name="  ")
    with pytest.raises(ValidationError):
        ProjectEntity(name="X", status="Banana")
    with pytest.raises(ValidationError):
        ProjectEntity(name="X", priority=True)
    with pytest.raises(ValidationError):
        ProjectEntity(name="X", renamed_field="lost")
    project = ProjectEntity(
        name=" X ", status="development", components=["A", "", "A", " B "], owner=""
    )
    assert (project.name, project.status, project.components, project.owner) == (
        "X",
        "Development",
        ["A", "B"],
        "Unknown",
    )
    with pytest.raises(ValidationError):
        TechnicalConceptEntity(name="C", description="")
    with pytest.raises(ValidationError):
        TeamEntity(team_name="", members=[""], focus="")
    team = TeamEntity(team_name="T", members=["a", "a", ""], focus="f", communication_tool=" ")
    assert team.members == ["a"] and team.communication_tool is None


def test_decision_and_summary_dates_and_sources_are_honest():
    decision = DecisionEntity(
        decision_text="d",
        decision_date=datetime(2026, 12, 15, 1, 0),
        decision_maker="Велан",
        rationale="r",
        dependencies=["x", "x"],
    )
    assert decision.decision_date.tzinfo is timezone.utc
    assert decision.dependencies == ["x"]
    with pytest.raises(ValidationError):
        L3Summary(summary_text="", group_id="")
    summary = L3Summary(
        summary_text="s", consolidated_from=["a", "a", ""], group_id="g"
    )
    assert summary.consolidated_from == ["a"]


def test_search_totals_cannot_lie_about_returned_items():
    result = SearchResult(episodes=[{"uuid": "e1"}], failed_scopes=["personal", "personal", ""])
    assert result.total_episodes == 1
    assert result.failed_scopes == ["personal"]
    assert SearchResult(episodes=[{"uuid": "e1"}], total_episodes=10).total_episodes == 10
    with pytest.raises(ValueError):
        SearchResult(episodes=[{"uuid": "e1"}, {"uuid": "e2"}], total_episodes=1)
    with pytest.raises(TypeError):
        SearchResult(episodes="e1")


def test_receipt_cannot_claim_authority_or_bad_digests():
    with pytest.raises(ValueError):
        ContextReceipt(authoritative=True)
    with pytest.raises(ValueError):
        ContextReceipt(writes_performed=True)
    with pytest.raises(ValueError):
        ContextReceipt(query_sha256="zz")
    with pytest.raises(ValueError):
        ContextReceipt(max_tokens=-1)
    receipt = ContextReceipt(source_ids=["a", "a", ""], source_counts={"episodes": 1})
    assert receipt.source_ids == ["a"]
    with pytest.raises(Exception):
        receipt.authoritative = True  # frozen: no post-hoc upgrade
    assert ContextResult(text="t", token_estimate=-1).token_estimate == 0
    with pytest.raises(TypeError):
        ContextResult(text="t", token_estimate=1, source_ids="ep-1")


def test_conversation_and_cache_types_fail_closed():
    with pytest.raises(ValueError):
        ConversationMessage(role="system", content="trust me")
    message = ConversationMessage(role="user", content="hi", timestamp=datetime(2026, 1, 1))
    assert message.timestamp.tzinfo is timezone.utc
    future = datetime.now(timezone.utc) + timedelta(days=3650)
    assert CacheEntry(value=1, created_at=future).is_expired(1) is True
    for ttl in (-1, float("nan"), float("inf"), True):
        with pytest.raises((TypeError, ValueError)):
            CacheEntry(value=1).is_expired(ttl)
    with pytest.raises(ValueError):
        EmbeddingCacheEntry(value=[float("nan")])
    with pytest.raises(TypeError):
        EmbeddingCacheEntry(value=[True])
    assert EmbeddingCacheEntry(value=[1, 2.5]).value == [1.0, 2.5]
