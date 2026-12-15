"""Config fail-fast bounds: a bad env value must not silently merge memory
scopes, disable ceilings, or turn a slice limit into unbounded input."""

import pytest
from pydantic import ValidationError

from core.config import (
    AppSettings,
    CacheSettings,
    DatabaseSettings,
    LLMSettings,
    MemorySettings,
)


def test_app_limits_reject_negative_zero_huge_and_bool():
    for kwargs in (
        {"MAX_CHAT_TURN_CHARS": -5},
        {"MAX_CHAT_TURN_CHARS": 10**12},
        {"MAX_CONTEXT_TOKENS": 0},
        # -1 would slice chunk[:-1]: nearly the whole chunk embedded.
        {"MAX_EMBEDDING_CHARS": -1},
        {"WRITE_SEMAPHORE_LIMIT": 0},
        {"CONVERSATION_BUFFER_MAX_MESSAGES": 100000},
        {"RECENT_MEMORIES_MAX_SIZE": -3},
        {"RATE_LIMIT_MAX_ATTEMPTS": 0},
        {"RATE_LIMIT_BASE_SLEEP": -2},
        {"RATE_LIMIT_BASE_SLEEP": float("inf")},
        {"RATE_LIMIT_BASE_SLEEP": float("nan")},
        {"MAX_CHAT_TURN_CHARS": True},
    ):
        with pytest.raises(ValidationError):
            AppSettings(_env_file=None, **kwargs)
    # 0 recent memories is the documented off switch and stays legal.
    assert AppSettings(_env_file=None, RECENT_MEMORIES_MAX_SIZE=0).recent_memories_max_size == 0


def test_cache_limits_are_finite_and_positive():
    for kwargs in (
        {"EMBEDDING_CACHE_MAX_SIZE": 0},
        {"EMBEDDING_CACHE_MAX_SIZE": 10**9},
        {"EMBEDDING_CACHE_TTL_HOURS": -1},
        {"EMBEDDING_CACHE_TTL_HOURS": 10**6},
    ):
        with pytest.raises(ValidationError):
            CacheSettings(_env_file=None, **kwargs)


def test_memory_group_ids_cannot_collide_or_be_empty():
    # Colliding ids would merge personal/project graph partitions.
    with pytest.raises(ValidationError):
        MemorySettings(_env_file=None, PERSONAL_GROUP_ID="same", PROJECT_GROUP_ID=" same ")
    with pytest.raises(ValidationError):
        MemorySettings(_env_file=None, KNOWLEDGE_GROUP_ID="")
    with pytest.raises(ValidationError):
        MemorySettings(_env_file=None, EXPERIENCE_GROUP_ID="  ")
    with pytest.raises(ValidationError):
        MemorySettings(_env_file=None, PERSONAL_GROUP_ID="a\nb")
    ok = MemorySettings(_env_file=None, PERSONAL_GROUP_ID=" velan-personal ")
    assert ok.personal_group_id == "velan-personal"
    with pytest.raises(ValidationError):
        MemorySettings(_env_file=None, FRACTAL_RECALL_TIMEOUT_SECONDS=float("nan"))


def test_llm_models_and_effort_are_validated():
    with pytest.raises(ValidationError):
        LLMSettings(_env_file=None, OPENAI_MODEL=" ")
    with pytest.raises(ValidationError):
        LLMSettings(_env_file=None, EMBEDDING_MODEL="")
    with pytest.raises(ValidationError):
        LLMSettings(_env_file=None, GRAPHITI_OPENAI_REASONING_EFFORT="turbo")
    ok = LLMSettings(_env_file=None, GRAPHITI_OPENAI_REASONING_EFFORT=" High ")
    assert ok.graphiti_openai_reasoning_effort == "high"


def test_neo4j_uri_scheme_host_and_no_embedded_credentials():
    for uri in ("http://localhost:7687", "bolt://", "bolt://user:pass@host:7687",
                "bolt://host:notaport", "localhost:7687"):
        with pytest.raises(ValidationError):
            DatabaseSettings(_env_file=None, NEO4J_URI=uri)
    with pytest.raises(ValidationError):
        DatabaseSettings(_env_file=None, NEO4J_USER=" ")
    with pytest.raises(ValidationError):
        DatabaseSettings(_env_file=None, NEO4J_DATABASE="")
    ok = DatabaseSettings(_env_file=None, NEO4J_URI=" neo4j+s://example.com:7687 ")
    assert ok.neo4j_uri == "neo4j+s://example.com:7687"
