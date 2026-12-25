"""
Centralized Configuration Module

All application settings in one place with validation.
"""

import os
import unicodedata
from decimal import Decimal
from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from pydantic import (Field, SecretStr, ValidationError,
                      field_validator, model_validator)
from pydantic_settings import BaseSettings

from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
    safe_type_name,
)
from core.model_policy import (
    MAX_MODEL_CHARS,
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


def _is_real(value, cls) -> bool:
    # Real type only: isinstance() consults a hostile __class__
    # property (probed 2026-12-17: KeyboardInterrupt/SystemExit/custom
    # BaseException with a secret escaped verbatim through every
    # settings entry point and secret_value(), and a __class__=str
    # spoof hit str.__str__ as raw TypeError). Honest subclasses
    # still pass and are read through the base class.
    return issubclass(type(value), cls)


def _plain(value) -> str:
    # A str subclass can lie in strip()/len()/__iter__ and forge a clean
    # identity over different stored characters; rebuild from storage.
    return str.__str__(value)


def _script(ch: str) -> str:
    name = unicodedata.name(ch, "")
    return name.split(" ", 1)[0] if name else ""


# Blank-rendering glyphs whose category looks ordinary (So/Lo/Mn), plus
# private-use (Co) and noncharacter (Cn) code points: "personal\u2800"
# renders exactly as "personal" while partitioning memory separately,
# "gpt\u2800" silently reroutes model policy, and an invisible-only
# secret attests as present in validate().
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
# Egyptian full/half blank (Lo) and musical null notehead (So)
# render as nothing too; invisible Mn modifiers (Mongolian FVS,
# Egyptian mirror/damaged, Khitan filler) likewise (2026-12-16:
# "gpt-5"+blank, "personal"+format-Mn, blank-only secret passed).
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc-class viramas (plus musical combining stems) render as nothing after
# a base letter, unlike visible Mc vowel signs: "personal"+U+A9C0 minted
# a parallel memory scope, "gpt-5"+virama a twin model name that silently
# reroutes/fails provider policy, and "neo4j"+virama a twin db identity
# (same set as instance/authorship/read_receipts/provenance).
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_invisible(ch: str) -> bool:
    return ch in _BLANK_GLYPHS or ch in _FORMAT_MN or ch in _MC_VIRAMAS \
        or unicodedata.category(ch) in {"Co", "Cn"}


def _has_visible_base(text: str) -> bool:
    # Letters/numbers/other-symbols only: a bare "$"/"+" (Sc/Sm) attested
    # a phantom model/user/group nobody can read back as an identity.
    return any((unicodedata.category(ch)[0] in "LN"
                or unicodedata.category(ch) == "So")
               and not _is_invisible(ch) for ch in text)


def _clean_required(value, *, field: str, max_length: int = 200,
                    forbid_whitespace: bool = False,
                    identity: bool = False) -> str:
    """Strip and require a sane identifier; never echo the value in errors."""
    if not _is_real(value, str):
        raise ValueError(f"{field} must be a string")
    cleaned = _plain(value).strip()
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
    if any(_is_invisible(ch) for ch in cleaned) \
            or not _has_visible_base(cleaned):
        raise ValueError(f"{field} must not contain invisible characters")
    if forbid_whitespace and any(ch.isspace() for ch in cleaned):
        raise ValueError(f"{field} must not contain whitespace")
    if identity:
        # Group ids partition memory: case/NFKC/invisible/homoglyph twins
        # mint a parallel scope or hide a collision between scopes.
        if unicodedata.normalize("NFKC", cleaned) != cleaned:
            raise ValueError(f"{field} must be NFKC-stable")
        # Box/block and colon twins render as the honest dash/colon
        # group id while partitioning separately (probed 2026-12-16:
        # "personal"+U+2500/U+2236 accepted); honest ":"/"-" stay legal.
        # Dash/underscore/apostrophe twins do the same beside the
        # honest "-"/"_"/"'" group id ("personal"+U+2010+"x" accepted
        # as a parallel scope, probed 2026-12-16).
        # Pipe/backslash twins render as the honest "|"/"\\" group id
        # while partitioning separately, and non-ASCII Nd digits parse
        # as the ASCII number: personal "a|x" beside project
        # "a"+U+00A6+"x" (and "a1" beside "a"+U+0661) passed with the
        # scope collision invisible (probed 2026-12-16; central
        # registry, imported whole). Identity branch only: model and
        # neo4j names keep their own rules.
        if any(ch.isspace() or ch in "/\\[]"
               or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
               or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
               or ch in IDENTIFIER_COLON_LOOKALIKES
               or ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
               or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
               or has_identifier_dot_lookalike(cleaned)
               or ch == "\u00ad"
               or "\ufe00" <= ch <= "\ufe0f"
               or "\U000e0100" <= ch <= "\U000e01ef"
               or unicodedata.category(ch) in {"Me", "Mn"}
               and unicodedata.combining(ch) for ch in cleaned) \
                or has_non_ascii_decimal_digit(cleaned):
            raise ValueError(f"{field} must not contain invisible characters")
        scripts = {_script(ch) for ch in cleaned if ch.isalpha()}
        scripts.discard("")
        if len(scripts) > 1:
            raise ValueError(f"{field} must not mix scripts")
        # The name-based script above counts every exotic-Latin letter
        # as plain "LATIN", so "ɑlice" (IPA alpha) / "ᴀlice" (small
        # capital) minted a parallel scope beside "alice" while the
        # central guard used by identity/instance refuses them
        # (probed 2026-12-16: 8 of 9 latin-lookalike bucket ranges
        # passed). Central check in addition, not instead: the script
        # check above stays stricter (Han+Latin), pure-block ids stay
        # legal under both.
        if is_mixed_script_identifier(cleaned):
            raise ValueError(f"{field} must not mix scripts")
    return cleaned


def _reject_bool(value, *, field: str):
    # bool is an int subclass: True would silently become a limit of 1.
    if _is_real(value, bool):
        raise ValueError(f"{field} must be a number, not a boolean")
    # Anything but a number or its text is refused here: pydantic's own
    # number validators probe unknown objects with isinstance(), so a
    # hostile __class__ escaped them verbatim with its secret.
    if not _is_real(value, (int, float, str, bytes, Decimal)):
        raise ValueError(f"{field} must be a number")
    return value


def _stored_secret(value):
    """Stored characters of a SecretStr/str, never caller methods.

    A SecretStr subclass overriding get_secret_value() attested a
    forged credential as the validated one (and could leak a raw
    BaseException), and a str subclass overriding encode() sent
    different bytes than the stored secret (probed 2026-12-17).
    Read through the base classes; a mutated non-str store is not a
    secret at all. Returns None when there is no stored string."""
    if _is_real(value, SecretStr):
        try:
            value = SecretStr.get_secret_value(value)
        except BaseException:
            return None
    if not _is_real(value, str):
        return None
    return _plain(value)


def secret_value(value) -> str:
    """Plain value of a secret field for its one legitimate consumer.

    Fields are SecretStr so repr/str/model_dump/validation errors never
    carry the credential; consumers unwrap explicitly here instead of
    relying on the field being a plain str."""
    stored = _stored_secret(value)
    return stored if stored is not None else ""


def _clean_secret(value, *, field: str, max_length: int = 4096) -> str:
    """Bound a credential without echoing it; empty stays empty so
    validate() can report it missing. Interior spaces are legitimate in
    passphrases, controls/format/surrogates never are."""
    if _is_real(value, SecretStr):
        value = _stored_secret(value)
    if not _is_real(value, str):
        raise ValueError(f"{field} must be a string")
    value = _plain(value).strip()
    if len(value) > max_length:
        raise ValueError(f"{field} is too long")
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
           for ch in value):
        raise ValueError(f"{field} must not contain control characters")
    if value and (any(_is_invisible(ch) for ch in value)
                  or not any(unicodedata.category(ch)[0] in "LNSP"
                             and not _is_invisible(ch) for ch in value)):
        raise ValueError(f"{field} must not contain invisible characters")
    return value


class _SecretSettings(BaseSettings):
    """Settings section carrying a credential.

    SecretStr + hide_input_in_errors mask repr/str and the printed
    ValidationError, but pydantic still puts the raw input in
    ``exc.errors()`` — one logged errors() dict would leak the secret.
    Rebuild the error with masked inputs before it escapes."""

    def __init__(self, **values):
        try:
            super().__init__(**values)
        except ValidationError as exc:
            raise _masked_validation_error(safe_type_name(self), exc) from None

    @classmethod
    def model_validate(cls, obj, **kwargs):
        try:
            return super().model_validate(obj, **kwargs)
        except ValidationError as exc:
            raise _masked_validation_error(safe_type_name(cls), exc) from None

    @classmethod
    def model_validate_json(cls, json_data, **kwargs):
        try:
            return super().model_validate_json(json_data, **kwargs)
        except ValidationError as exc:
            raise _masked_validation_error(safe_type_name(cls), exc) from None


def _masked_validation_error(title: str, exc: ValidationError) -> ValidationError:
    line_errors = []
    for err in exc.errors(include_url=False):
        line = {"type": err["type"], "loc": err["loc"],
                "input": "**********"}
        if err.get("ctx"):
            line["ctx"] = err["ctx"]
        line_errors.append(line)
    return ValidationError.from_exception_data(title, line_errors)


class DatabaseSettings(_SecretSettings):
    """Neo4j database configuration."""

    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: SecretStr = Field(default=SecretStr(""), alias="NEO4J_PASSWORD")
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
            port = parsed.port
        except ValueError:
            raise ValueError("NEO4J_URI has an invalid port") from None
        if port is not None and not 1 <= port <= 65535:
            raise ValueError("NEO4J_URI has an invalid port")
        if parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
            # Query/fragment/path can smuggle credentials or a second
            # target past diagnostics that only show scheme+host.
            raise ValueError("NEO4J_URI must be scheme://host[:port] only")
        host = parsed.hostname
        if not host.isascii() or any(
                not (ch.isalnum() or ch in ".-:") for ch in host):
            raise ValueError("NEO4J_URI host must be ASCII (punycode) or IP")
        if ":" in host:  # IPv6 literal
            host = f"[{host}]"
        return f"{parsed.scheme.lower()}://{host.lower()}" + (
            f":{port}" if port is not None else "")

    @field_validator("neo4j_password", mode="before")
    @classmethod
    def _validate_password(cls, value):
        return _clean_secret(value, field="NEO4J_PASSWORD")

    @field_validator("neo4j_user", "neo4j_database", mode="before")
    @classmethod
    def _validate_names(cls, value, info):
        cleaned = _clean_required(value, field=info.field_name.upper())
        # Path/box/colon look-alikes render as the honest user/database
        # spelling yet partition as a parallel account (same central
        # registries the Graphiti client identity guard refuses).
        if any(ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
               or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
               or ch in IDENTIFIER_COLON_LOOKALIKES for ch in cleaned):
            raise ValueError(
                f"{info.field_name.upper()} must not contain "
                "look-alike characters")
        return cleaned

    # hide_input_in_errors: a validator error must not echo the secret
    # input_value back into logs (SecretStr alone does not mask that).
    model_config = {"env_file": ".env", "extra": "ignore",
                    "populate_by_name": True, "hide_input_in_errors": True}


class LLMSettings(_SecretSettings):
    """LLM and embedding configuration."""

    openai_api_key: SecretStr = Field(default=SecretStr(""), alias="OPENAI_API_KEY")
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
        # Same bound as model_policy/llm/doctor (MAX_MODEL_CHARS):
        # the generic 200 cap refused configured 201-256 char model
        # names the runtime and doctor accept (probed 2026-12-17).
        return _clean_required(
            value, field=info.field_name.upper(),
            max_length=MAX_MODEL_CHARS, forbid_whitespace=True)

    @field_validator("graphiti_openai_reasoning_effort", mode="before")
    @classmethod
    def _normalise_effort(cls, value):
        return _plain(value).strip().lower() if _is_real(value, str) else value

    # hide_input_in_errors: a validator error must not echo the secret
    # input_value back into logs (SecretStr alone does not mask that).
    model_config = {"env_file": ".env", "extra": "ignore",
                    "populate_by_name": True, "hide_input_in_errors": True}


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

    model_config = {"env_file": ".env", "extra": "ignore",
                    "populate_by_name": True}


# Visual-twin skeleton for group-id collision checks (same registries
# as Observer/access_gate): casefold alone let personal="l1" beside
# project="I1", "O0"/"00" and all-Cyrillic "асе" beside Latin "ace"
# partition memory into scopes nobody can tell apart in logs or UI
# (probed 2026-12-16). Upper twins fold before casefold so В/B, Н/H,
# Т/T survive; same-script l/I/1 and O/0 fold too. S/5, Z/2, B/8 and
# multi-glyph rn/m, cl/d stay distinct. Stored ids verbatim; a single
# twin-shaped id alone stays valid.
_GROUP_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_GROUP_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_GROUP_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _group_identity_key(value: str) -> str:
    key = value.translate(_GROUP_SKELETON_UPPER).casefold() \
        .translate(_GROUP_SKELETON).translate(_GROUP_SAME_SCRIPT)
    # Legacy defence, same fold as core/identity._identity_key: a
    # pipe/backslash twin or Nd digit that reached a scope id before
    # the entrance refusal still collides with the honest spelling
    # here, so the scope-collision check sees it. The whole registry
    # folds onto "|", the only honest glyph of the class in a group
    # id (an honest backslash is refused above).
    return "".join(
        "|" if ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
        else str(unicodedata.digit(ch))
        if ord(ch) > 127 and unicodedata.category(ch) == "Nd"
        else ch
        for ch in key)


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
            value, field=info.field_name.upper(), max_length=128,
            identity=True)

    @model_validator(mode="after")
    def _group_ids_must_not_collide(self):
        # Equal group ids silently merge memory scopes: personal facts
        # would be written into (and recalled from) the project/knowledge
        # graph partition. Fail fast instead of leaking across scopes.
        ids = [self.personal_group_id, self.project_group_id,
               self.knowledge_group_id, self.experience_group_id]
        if len({_group_identity_key(i) for i in ids}) != len(ids):
            raise ValueError(
                "personal/project/knowledge/experience group ids must differ")
        return self

    @field_validator("recall_mode", mode="before")
    @classmethod
    def _normalise_recall(cls, value):
        return _plain(value).strip().lower() if _is_real(value, str) else value

    @field_validator("recall_timeout_seconds", mode="before")
    @classmethod
    def _no_bool_timeout(cls, value):
        return _reject_bool(value, field="recall_timeout_seconds")

    model_config = {"env_file": ".env", "extra": "ignore",
                    "populate_by_name": True}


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

    model_config = {"env_file": ".env", "extra": "ignore",
                    "populate_by_name": True}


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

        # Re-run every field validator on current values, not just
        # presence: fields mutated after construction (bad URI, colliding
        # group ids, huge limits, bidi secret) must not report healthy.
        # Error text carries field+reason only, never the value itself.
        sections = [
            ("db", DatabaseSettings), ("llm", LLMSettings),
            ("cache", CacheSettings), ("memory", MemorySettings),
            ("app", AppSettings),
        ]
        for attr, cls in sections:
            section = getattr(self, attr, None)
            values = {}
            for name in cls.model_fields:
                if section is None or not hasattr(section, name):
                    errors.append(f"{attr}.{name} is missing")
                else:
                    field = cls.model_fields[name]
                    values[field.alias or name] = getattr(section, name)
            if len(values) != len(cls.model_fields):
                continue
            try:
                cls(**values)
            except Exception as exc:  # pydantic ValidationError et al.
                detail = getattr(exc, "errors", None)
                if callable(detail):
                    for err in detail():
                        loc = ".".join(str(x) for x in err.get("loc", ()))
                        msg = " ".join(str(err.get("msg", "invalid")).split())
                        errors.append(f"{attr}.{loc}: {msg[:160]}")
                else:
                    errors.append(f"{attr}: invalid configuration")

        def _present(section, name) -> bool:
            value = secret_value(getattr(section, name, None))
            return bool(_plain(value).strip())

        if not _present(self.db if hasattr(self, "db") else None, "neo4j_uri"):
            errors.append("NEO4J_URI is required")
        if not _present(self.db if hasattr(self, "db") else None, "neo4j_user"):
            errors.append("NEO4J_USER is required")
        if not _present(self.db if hasattr(self, "db") else None, "neo4j_password"):
            errors.append("NEO4J_PASSWORD is required")
        if not _present(self.llm if hasattr(self, "llm") else None, "openai_api_key"):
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
