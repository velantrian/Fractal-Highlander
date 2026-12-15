"""
Centralized Configuration Module

All application settings in one place with validation.
"""

import os
import unicodedata
from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings

from core.model_policy import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GRAPHITI_MODEL,
    DEFAULT_GRAPHITI_SMALL_MODEL,
    DEFAULT_OPENAI_REASONING_EFFORT,
)


def _env_flag(name: str, default: str = "0") -> bool:
    """Parse boolean from environment variable."""
    val = (os.getenv(name, default) or "").strip().lower()
    return val in {"1", "true", "yes", "y", "on"}


def _clean_required(value, *, field: str, max_length: int = 200,
                    forbid_whitespace: bool = False) -> str:
    """Strip and require a sane identifier; never echo the value in errors."""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field} must not be empty")
    if len(cleaned) > max_length:
        raise ValueError(f"{field} is too long")
    # Cc controls, Cf format chars (bidi overrides, zero-width), Cs lone
    # surrogates and Zl/Zp separators make look-alike identifiers: a group
    # id "personal\u202e" renders as another scope while partitioning
    # separately, and a surrogate crashes later UTF-8 encoding.
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
           for ch in cleaned):
        raise ValueError(f"{field} must not contain control characters")
    if forbid_whitespace and any(ch.isspace() for ch in cleaned):
        raise ValueError(f"{field} must not contain whitespace")
    return cleaned


def _reject_bool(value, *, field: str):
    # bool is an int subclass: True would silently become a limit of 1.
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a number, not a boolean")
    return value


def _clean_secret(value, *, field: str, max_length: int = 4096) -> str:
    """Bound a credential without echoing it; empty stays empty so
    validate() can report it missing. Interior spaces are legitimate in
    passphrases, controls/format/surrogates never are."""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    if len(value) > max_length:
        raise ValueError(f"{field} is too long")
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
           for ch in value):
        raise ValueError(f"{field} must not contain control characters")
    return value


class DatabaseSettings(BaseSettings):
    """Neo4j database configuration."""

    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field(default="", alias="NEO4J_PASSWORD")
    neo4j_database: str = Field(default="neo4j", alias="NEO4J_DATABASE")

    @field_validator("neo4j_uri", mode="before")
    @classmethod
    def _validate_uri(cls, value):
        cleaned = _clean_required(
            value, field="NEO4J_URI", max_length=500, forbid_whitespace=True)
        parsed = urlparse(cleaned)
        if parsed.scheme not in {
                "bolt", "bolt+s", "bolt+ssc", "neo4j", "neo4j+s", "neo4j+ssc"}:
            raise ValueError("NEO4J_URI must use a bolt/neo4j scheme")
        if not parsed.hostname:
            raise ValueError("NEO4J_URI must name a host")
        if parsed.username or parsed.password:
            # Credentials belong in NEO4J_USER/PASSWORD, not in a URI that
            # may be logged or copied into diagnostics.
            raise ValueError("NEO4J_URI must not embed credentials")
        try:
            parsed.port
        except ValueError:
            raise ValueError("NEO4J_URI has an invalid port") from None
        return cleaned

    @field_validator("neo4j_password", mode="before")
    @classmethod
    def _validate_password(cls, value):
        return _clean_secret(value, field="NEO4J_PASSWORD")

    @field_validator("neo4j_user", "neo4j_database", mode="before")
    @classmethod
    def _validate_names(cls, value, info):
        return _clean_required(value, field=info.field_name.upper())

    model_config = {"env_file": ".env", "extra": "ignore"}


class LLMSettings(BaseSettings):
    """LLM and embedding configuration."""

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_model: str = Field(default=DEFAULT_CHAT_MODEL, alias="OPENAI_MODEL")
    graphiti_openai_model: str = Field(
        default=DEFAULT_GRAPHITI_MODEL,
        alias="GRAPHITI_OPENAI_MODEL",
    )
    graphiti_openai_small_model: str = Field(
        default=DEFAULT_GRAPHITI_SMALL_MODEL,
        alias="GRAPHITI_OPENAI_SMALL_MODEL",
    )
    # Same effort vocabulary core/llm.py actually sends to providers;
    # an unknown value would otherwise fail (or be ignored) per request.
    graphiti_openai_reasoning_effort: Literal["none", "low", "medium", "high"] = Field(
        default=DEFAULT_OPENAI_REASONING_EFFORT,
        alias="GRAPHITI_OPENAI_REASONING_EFFORT",
    )
    embedding_model: str = Field(default=DEFAULT_EMBEDDING_MODEL, alias="EMBEDDING_MODEL")

    @field_validator("openai_api_key", mode="before")
    @classmethod
    def _validate_api_key(cls, value):
        return _clean_secret(value, field="OPENAI_API_KEY")

    @field_validator(
        "openai_model", "graphiti_openai_model",
        "graphiti_openai_small_model", "embedding_model", mode="before")
    @classmethod
    def _validate_models(cls, value, info):
        return _clean_required(
            value, field=info.field_name.upper(), forbid_whitespace=True)

    @field_validator("graphiti_openai_reasoning_effort", mode="before")
    @classmethod
    def _normalise_effort(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    model_config = {"env_file": ".env", "extra": "ignore"}


class CacheSettings(BaseSettings):
    """Cache configuration."""

    # The cache file is whole-JSON (~14MB per 1k vectors): an unbounded
    # size is an unbounded RAM/disk/rewrite cost, 0/negative disables
    # caching silently, and a negative TTL expires every entry at once.
    embedding_cache_max_size: int = Field(
        default=10000, ge=1, le=50000, alias="EMBEDDING_CACHE_MAX_SIZE")
    embedding_cache_ttl_hours: int = Field(
        default=168, ge=1, le=8760, alias="EMBEDDING_CACHE_TTL_HOURS")

    @field_validator(
        "embedding_cache_max_size", "embedding_cache_ttl_hours", mode="before")
    @classmethod
    def _no_bools(cls, value, info):
        return _reject_bool(value, field=info.field_name)

    model_config = {"env_file": ".env", "extra": "ignore"}


class MemorySettings(BaseSettings):
    """Memory layer configuration."""

    personal_group_id: str = Field(default="personal", alias="PERSONAL_GROUP_ID")
    project_group_id: str = Field(default="project", alias="PROJECT_GROUP_ID")
    knowledge_group_id: str = Field(default="knowledge", alias="KNOWLEDGE_GROUP_ID")
    experience_group_id: str = Field(default="experience", alias="EXPERIENCE_GROUP_ID")

    # Pre-reply retrieval policy. AUTO skips only clearly trivial turns.
    recall_mode: Literal["off", "auto", "always"] = Field(
        default="auto",
        alias="FRACTAL_MEMORY_RECALL",
    )
    # Hard fail-soft budget for pre-reply memory retrieval. A timeout degrades
    # recall only; it must never block the model reply path.
    recall_timeout_seconds: float = Field(
        default=2.5,
        gt=0.0,
        le=30.0,
        allow_inf_nan=False,
        alias="FRACTAL_RECALL_TIMEOUT_SECONDS",
    )

    @field_validator(
        "personal_group_id", "project_group_id",
        "knowledge_group_id", "experience_group_id", mode="before")
    @classmethod
    def _validate_group_ids(cls, value, info):
        return _clean_required(
            value, field=info.field_name.upper(), max_length=128)

    @model_validator(mode="after")
    def _group_ids_must_not_collide(self):
        # Equal group ids silently merge memory scopes: personal facts
        # would be written into (and recalled from) the project/knowledge
        # graph partition. Fail fast instead of leaking across scopes.
        ids = [self.personal_group_id, self.project_group_id,
               self.knowledge_group_id, self.experience_group_id]
        if len(set(ids)) != len(ids):
            raise ValueError(
                "personal/project/knowledge/experience group ids must differ")
        return self

    @field_validator("recall_timeout_seconds", mode="before")
    @classmethod
    def _no_bool_timeout(cls, value):
        return _reject_bool(value, field="recall_timeout_seconds")

    model_config = {"env_file": ".env", "extra": "ignore"}


class AppSettings(BaseSettings):
    """Application-level settings."""

    # Negative/zero limits are not harmless: max_embedding_chars=-1 slices
    # chunk[:-1] (nearly unbounded embedding input), a negative chat limit
    # routes every turn down the long-message path, and huge values remove
    # the RAM/prompt/cost ceiling these settings exist to provide.
    max_chat_turn_chars: int = Field(
        default=12000, ge=1, le=200000, alias="MAX_CHAT_TURN_CHARS")
    max_context_tokens: int = Field(
        default=4000, ge=1, le=128000, alias="MAX_CONTEXT_TOKENS")
    max_embedding_chars: int = Field(
        default=12000, ge=1, le=100000, alias="MAX_EMBEDDING_CHARS")

    write_semaphore_limit: int = Field(
        default=2, ge=1, le=64, alias="WRITE_SEMAPHORE_LIMIT")

    conversation_buffer_max_messages: int = Field(
        default=12,
        ge=1,
        le=1000,
        alias="CONVERSATION_BUFFER_MAX_MESSAGES",
    )
    # 0 is the documented off switch in memory_ops (max_size > 0 check).
    recent_memories_max_size: int = Field(
        default=20, ge=0, le=1000, alias="RECENT_MEMORIES_MAX_SIZE")

    rate_limit_max_attempts: int = Field(
        default=12, ge=1, le=30, alias="RATE_LIMIT_MAX_ATTEMPTS")
    rate_limit_base_sleep: float = Field(
        default=2.0, ge=0.0, le=30.0, allow_inf_nan=False,
        alias="RATE_LIMIT_BASE_SLEEP")

    @field_validator(
        "max_chat_turn_chars", "max_context_tokens", "max_embedding_chars",
        "write_semaphore_limit", "conversation_buffer_max_messages",
        "recent_memories_max_size", "rate_limit_max_attempts",
        "rate_limit_base_sleep", mode="before")
    @classmethod
    def _no_bools(cls, value, info):
        return _reject_bool(value, field=info.field_name)

    model_config = {"env_file": ".env", "extra": "ignore"}


class Config:
    """Main configuration class aggregating all settings."""

    def __init__(self):
        self.db = DatabaseSettings()
        self.llm = LLMSettings()
        self.cache = CacheSettings()
        self.memory = MemorySettings()
        self.app = AppSettings()

    def validate(self) -> list[str]:
        """Validate configuration and return list of errors."""
        errors = []

        # Re-check types/content, not just truthiness: fields mutated
        # after construction (config.db.neo4j_uri = 123 / "  ") must not
        # report a healthy configuration to the doctor.
        def _present(value) -> bool:
            return isinstance(value, str) and bool(value.strip())

        if not _present(self.db.neo4j_uri):
            errors.append("NEO4J_URI is required")
        if not _present(self.db.neo4j_user):
            errors.append("NEO4J_USER is required")
        if not _present(self.db.neo4j_password):
            errors.append("NEO4J_PASSWORD is required")
        if not _present(self.llm.openai_api_key):
            errors.append("OPENAI_API_KEY is required")

        return errors


@lru_cache(maxsize=1)
def get_config() -> Config:
    """Get singleton configuration instance."""
    return Config()


class Settings:
    """Legacy settings compatibility shim. Prefer get_config()."""

    def __init__(self):
        config = get_config()

        # Compatibility-only flags from the pre-SimpleChatAgent flow. Current
        # runtime chat persistence/retrieval does not consult these values, so
        # they stay out of active MemorySettings while preserving legacy attrs.
        self.CHAT_SAVE_EPISODES = _env_flag("CHAT_SAVE_EPISODES")
        self.CHAT_SAVE_BOT_EPISODES = _env_flag("CHAT_SAVE_BOT_EPISODES")
        self.CHAT_USE_GRAPHITI_SEARCH = _env_flag("CHAT_USE_GRAPHITI_SEARCH")

        self.EXPERIENCE_GROUP_ID = config.memory.experience_group_id
        self.KNOWLEDGE_GROUP_ID = config.memory.knowledge_group_id
        self.PERSONAL_GROUP_ID = config.memory.personal_group_id
        self.PROJECT_GROUP_ID = config.memory.project_group_id


settings = Settings()
