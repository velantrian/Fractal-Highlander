"""Central application types."""

import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, TypedDict

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# Clock-skew allowance before a cache entry dated in the future counts as
# expired instead of immortal.
_FUTURE_SKEW = timedelta(minutes=5)


_MAX_LABELS = 10_000
_MAX_LABEL_CHARS = 512
_MAX_COUNT_ENTRIES = 1_000
_MAX_COUNT = 10**12
_MAX_SEARCH_ITEMS = 10_000
_BAD_CATEGORIES = ("Cc", "Cf", "Cs", "Zl", "Zp")


def _plain_str(value: Any, *, name: str, max_chars: int) -> str:
    """Rebuild as exact str without invoking subclass hooks, bounded first."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if str.__len__(value) > max_chars:
        raise ValueError(f"{name} is too long")
    if type(value) is str:
        return value
    return str.encode(value, "utf-8", "surrogatepass").decode("utf-8", "surrogatepass")


def _iter_plain(values: Any) -> Any:
    # Unbound iterators: a list/tuple/dict subclass cannot inject hooks.
    if isinstance(values, list):
        return list.__iter__(values)
    if isinstance(values, tuple):
        return tuple.__iter__(values)
    return dict.__iter__(values)


def _clean_labels(values: Any, *, name: str) -> List[str]:
    """Copy a label list: no per-character strings, no dupes, no blanks."""
    if values is None:
        return []
    if isinstance(values, (str, bytes, dict)) or not isinstance(values, (list, tuple)):
        raise TypeError(f"{name} must be a list of strings")
    if len(values) > _MAX_LABELS:
        raise ValueError(f"{name} has too many entries")
    cleaned: List[str] = []
    seen = set()
    for value in _iter_plain(values):
        item = _plain_str(value, name=name, max_chars=_MAX_LABEL_CHARS + 64).strip()
        if len(item) > _MAX_LABEL_CHARS:
            raise ValueError(f"{name} entries are too long")
        if item and any(unicodedata.category(ch) in _BAD_CATEGORIES for ch in item):
            raise ValueError(f"{name} must not contain control or invisible characters")
        if item and item not in seen:
            seen.add(item)
            cleaned.append(item)
    return cleaned


def _clean_counts(values: Any, *, name: str) -> Dict[str, int]:
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise TypeError(f"{name} must be a dict of counts")
    if dict.__len__(values) > _MAX_COUNT_ENTRIES:
        raise ValueError(f"{name} has too many entries")
    cleaned: Dict[str, int] = {}
    for raw_key in _iter_plain(values):
        key = _plain_str(raw_key, name=f"{name} keys", max_chars=64)
        # Exact keys only: a padded/control key is a look-alike partition
        # (" episodes" vs "episodes"), never silently merged or attested.
        if not key or key != key.strip() or any(
            unicodedata.category(ch) in _BAD_CATEGORIES for ch in key
        ):
            raise ValueError(f"{name} keys must be exact inert tokens")
        value = dict.__getitem__(values, raw_key)
        cleaned[key] = _non_negative_int(value, name=f"{name} count")
    return cleaned


def _non_negative_int(value: Any, *, name: str) -> int:
    # Exact int, bounded: a 5000-digit count attested here crashes repr/json
    # downstream, and an int subclass can lie through __eq__/__lt__.
    if type(value) is not int or value < 0 or value > _MAX_COUNT:
        raise ValueError(f"{name} must be a non-negative int")
    return value


def _clean_digest(value: Any, *, name: str) -> str:
    digest = _plain_str(value, name=name, max_chars=128).strip().lower()
    if digest and not _SHA256_RE.match(digest):
        raise ValueError(f"{name} must be empty or a sha256 hex digest")
    return digest


class MemoryType(str, Enum):
    PERSONAL = "personal"
    PROJECT = "project"
    KNOWLEDGE = "knowledge"
    EXPERIENCE = "experience"


class EpisodeKind(str, Enum):
    CHAT_TURN = "chat_turn"
    CHAT_SUMMARY = "chat_summary"
    DOCUMENT = "document"
    EXPERIENCE = "experience"


class JobStage(str, Enum):
    PENDING = "pending"
    INGEST = "ingest"
    RATE_LIMITED = "rate_limited"
    DONE = "done"
    DONE_WITH_WARNINGS = "done_with_warnings"
    ERROR = "error"


class EpisodeDict(TypedDict, total=False):
    uuid: str
    content: str
    name: str
    score: float
    type: str
    group_id: str
    is_correction: bool
    episode_kind: str
    source_description: str
    created_at: Optional[str]


class EntityDict(TypedDict, total=False):
    uuid: str
    name: str
    summary: str
    score: float
    type: str
    group_id: str


class EdgeDict(TypedDict, total=False):
    uuid: str
    fact: str
    subject: Optional[str]
    object: Optional[str]
    relationship_type: Optional[str]
    name: Optional[str]
    score: float
    type: str
    group_id: str


class CommunityDict(TypedDict, total=False):
    uuid: str
    name: str
    summary: str
    score: float
    type: str
    group_id: str


class TimingProfile(TypedDict, total=False):
    chunking_time: float
    embedding_calls: int
    embedding_time: float
    graph_time: float
    total_time: float


class JobTiming(TypedDict, total=False):
    job_created_at: Optional[datetime]
    upload_request_started_at: Optional[datetime]
    ingest_started_at: Optional[datetime]
    ingest_finished_at: Optional[datetime]
    per_chunk: List[Dict[str, Any]]


class UploadJobStatus(TypedDict, total=False):
    stage: str
    total_chunks: Optional[int]
    processed_chunks: int
    started_at: str
    error: Optional[str]
    warnings: List[str]
    profile: TimingProfile
    timing: JobTiming
    message: str
    retry_in_seconds: float
    attempt: int


class IngestResult(TypedDict, total=False):
    status: str
    added: int
    skipped: int
    chunks: int
    elapsed: float
    warnings: List[str]


class RememberResult(TypedDict, total=False):
    status: str
    added: int
    skipped: int
    chunks: int
    elapsed: float
    warnings: List[str]
    reason: str



def _plain_copy(value: Any, *, budget: List[int], depth: int = 0) -> Any:
    """Deep-copy plain data without invoking hostile __deepcopy__/hooks."""
    budget[0] -= 1
    if budget[0] < 0 or depth > 20:
        raise ValueError("search result items are too large or too deep")
    if value is None or type(value) in (bool, int, float):
        if type(value) is int and abs(value) > _MAX_COUNT and value.bit_length() > 63:
            raise ValueError("search result integer is absurdly large")
        # Non-finite scores are carried: apply_mode_weights demotes them
        # instead of retrieval crashing on one malformed candidate.
        return value
    if isinstance(value, str):
        return _plain_str(value, name="search result text", max_chars=1_000_000)
    if isinstance(value, dict):
        if dict.__len__(value) > 1_000:
            raise ValueError("search result item has too many fields")
        out = {}
        for raw_key in _iter_plain(value):
            key = _plain_str(raw_key, name="search result field", max_chars=512)
            out[key] = _plain_copy(dict.__getitem__(value, raw_key), budget=budget, depth=depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        if len(value) > _MAX_SEARCH_ITEMS:
            raise ValueError("search result item list is too large")
        copied = [_plain_copy(v, budget=budget, depth=depth + 1) for v in _iter_plain(value)]
        return copied if isinstance(value, list) else tuple(copied)
    if type(value) is datetime:
        return value
    raise TypeError("search result items must contain plain data")


@dataclass
class SearchResult:
    episodes: List[EpisodeDict] = field(default_factory=list)
    entities: List[EntityDict] = field(default_factory=list)
    edges: List[EdgeDict] = field(default_factory=list)
    communities: List[CommunityDict] = field(default_factory=list)
    total_episodes: int = 0
    total_entities: int = 0
    total_edges: int = 0
    total_communities: int = 0
    failed_scopes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Totals describe the collections actually returned: an unset total
        # is filled from the list, a total smaller than the list is a lie,
        # a larger one may be a pre-truncation count and is kept.
        for items_name, total_name in (
            ("episodes", "total_episodes"),
            ("entities", "total_entities"),
            ("edges", "total_edges"),
            ("communities", "total_communities"),
        ):
            items = getattr(self, items_name)
            if isinstance(items, (str, bytes, dict)) or not isinstance(items, (list, tuple)):
                raise TypeError(f"{items_name} must be a list")
            # A tuple is kept as-is: apply_mode_weights owns rejecting it
            # before any mutation; converting here would hide that contract.
            if len(items) > _MAX_SEARCH_ITEMS:
                raise ValueError(f"{items_name} has too many entries")
            if isinstance(items, list):
                # Plain deep copy: the caller mutating a returned episode
                # dict must not rewrite this result, and a hostile dict
                # subclass must not run code through __deepcopy__.
                budget = [200_000]
                copied = []
                for item in _iter_plain(items):
                    if not isinstance(item, dict):
                        raise TypeError(f"{items_name} entries must be dicts")
                    copied.append(_plain_copy(item, budget=budget))
                items = copied
            setattr(self, items_name, items)
            total = _non_negative_int(getattr(self, total_name), name=total_name)
            if total == 0:
                total = len(items)
            elif total < len(items):
                raise ValueError(f"{total_name} is smaller than the returned {items_name}")
            setattr(self, total_name, total)
        self.failed_scopes = _clean_labels(self.failed_scopes, name="failed_scopes")


@dataclass(frozen=True)
class ContextReceipt:
    """Non-authoritative receipt for the context actually exposed to the model."""

    status: str = "OK"
    requested_mode: str = "auto"
    effective_mode: str = "local"
    reason: str = ""
    source_ids: List[str] = field(default_factory=list)
    source_counts: Dict[str, int] = field(default_factory=dict)
    query_sha256: str = ""
    context_sha256: str = ""
    max_tokens: int = 0
    token_estimate: int = 0
    truncated: bool = False
    authoritative: bool = False
    writes_performed: bool = False

    def __post_init__(self) -> None:
        # A receipt attests exposure, never authority or writes; frozen so
        # it cannot be upgraded after the context was rendered.
        if self.authoritative is not False or self.writes_performed is not False:
            raise ValueError("a context receipt is never authoritative and performs no writes")
        if not isinstance(self.truncated, bool):
            raise TypeError("truncated must be a bool")
        for name in ("status", "requested_mode", "effective_mode"):
            value = _plain_str(getattr(self, name), name=name, max_chars=128).strip()
            if not value:
                raise ValueError(f"{name} must be a non-empty string")
            if len(value) > 64 or any(
                unicodedata.category(ch) in _BAD_CATEGORIES for ch in value
            ):
                raise ValueError(f"{name} must be a short inert token")
            object.__setattr__(self, name, value)
        # Reason is operator/log material: one line, inert, capped. Scan
        # only a bounded head: output is capped at 2000 chars, so a 5M-char
        # reason must not cost a full per-character Python scan.
        raw_reason = _plain_str(self.reason, name="reason", max_chars=10_000_000)[:20_000]
        reason = "".join(
            " " if unicodedata.category(ch) in _BAD_CATEGORIES else ch
            for ch in raw_reason
        )
        object.__setattr__(self, "reason", " ".join(reason.split())[:2000])
        object.__setattr__(self, "source_ids", _clean_labels(self.source_ids, name="source_ids"))
        object.__setattr__(
            self, "source_counts", _clean_counts(self.source_counts, name="source_counts")
        )
        object.__setattr__(self, "query_sha256", _clean_digest(self.query_sha256, name="query_sha256"))
        object.__setattr__(
            self, "context_sha256", _clean_digest(self.context_sha256, name="context_sha256")
        )
        object.__setattr__(self, "max_tokens", _non_negative_int(self.max_tokens, name="max_tokens"))
        object.__setattr__(
            self, "token_estimate", _non_negative_int(self.token_estimate, name="token_estimate")
        )


def _inert_text(value: Any, *, name: str) -> str:
    """Exact str with lone surrogates replaced; C-speed fast path."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if type(value) is not str:
        value = str.encode(value, "utf-8", "surrogatepass").decode(
            "utf-8", "surrogatepass"
        )
    try:
        value.encode("utf-8")
        return value
    except UnicodeEncodeError:
        return "".join(
            "\ufffd" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in value
        )


@dataclass
class ContextResult:
    text: str
    token_estimate: int
    sources: Dict[str, int] = field(default_factory=dict)
    source_ids: List[str] = field(default_factory=list)
    failed_scopes: List[str] = field(default_factory=list)
    receipt: Optional[ContextReceipt] = None

    def __post_init__(self) -> None:
        # Fail-soft carrier: a negative estimate clamps to 0 and unreadable
        # source counts are carried as-is for the receipt builder/guard to
        # treat as "not evidence" — retrieval must not crash on metadata.
        # The receipt (attestation) is the strict boundary.
        # Text verbatim (incl. lone surrogates): the receipt digest is defined
        # over utf-8/replace of exactly this text; only subclass hooks go.
        if not isinstance(self.text, str):
            raise TypeError("text must be a string")
        if type(self.text) is not str:
            self.text = str.encode(self.text, "utf-8", "surrogatepass").decode(
                "utf-8", "surrogatepass"
            )
        if type(self.token_estimate) is not int:
            raise TypeError("token_estimate must be an int")
        self.token_estimate = min(_MAX_COUNT, max(0, self.token_estimate))
        if self.sources is None:
            self.sources = {}
        elif isinstance(self.sources, dict):
            if dict.__len__(self.sources) > _MAX_COUNT_ENTRIES:
                raise ValueError("sources has too many entries")
            self.sources = {
                k: dict.__getitem__(self.sources, k) for k in _iter_plain(self.sources)
            }
        else:
            raise TypeError("sources must be a dict of counts")
        self.source_ids = _clean_labels(self.source_ids, name="source_ids")
        self.failed_scopes = _clean_labels(self.failed_scopes, name="failed_scopes")
        if self.receipt is not None and not isinstance(self.receipt, ContextReceipt):
            raise TypeError("receipt must be a ContextReceipt or None")


@dataclass
class ConversationMessage:
    role: str
    content: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        # Only real conversation roles: a stored "system" message would be
        # replayed to the model as trusted instruction.
        # Exact plain role: a str subclass with lying __eq__ must not smuggle
        # "system" past the membership test into trusted replay.
        if type(self.role) is not str or self.role not in ("user", "assistant"):
            raise ValueError("role must be 'user' or 'assistant'")
        self.content = _inert_text(self.content, name="content")
        if type(self.timestamp) is not datetime:
            raise TypeError("timestamp must be a datetime")
        if self.timestamp.tzinfo is None:
            self.timestamp = self.timestamp.replace(tzinfo=timezone.utc)


@dataclass
class ConversationTurn:
    user: str
    assistant: str
    turn_index: int = 0

    def __post_init__(self) -> None:
        self.user = _inert_text(self.user, name="user")
        self.assistant = _inert_text(self.assistant, name="assistant")
        self.turn_index = _non_negative_int(self.turn_index, name="turn_index")


def _is_expired(created_at: datetime, ttl_hours: float) -> bool:
    if type(ttl_hours) not in (int, float):
        raise TypeError("ttl_hours must be a number")
    if not math.isfinite(ttl_hours) or ttl_hours < 0:
        raise ValueError("ttl_hours must be finite and non-negative")
    if type(created_at) is not datetime:
        raise TypeError("created_at must be a datetime")
    created = created_at
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    if created > now + _FUTURE_SKEW:
        return True  # future-dated entry must not become immortal
    # Compare in seconds: timedelta(hours=1e308) raises OverflowError, and
    # an absurd TTL honestly means "not expired", not a crash.
    return (now - created).total_seconds() > float(ttl_hours) * 3600.0


@dataclass
class CacheEntry:
    value: Any
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if type(self.created_at) is not datetime:
            raise TypeError("created_at must be a datetime")

    def is_expired(self, ttl_hours: float) -> bool:
        return _is_expired(self.created_at, ttl_hours)


@dataclass
class EmbeddingCacheEntry:
    value: List[float] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if type(self.created_at) is not datetime:
            raise TypeError("created_at must be a datetime")
        if isinstance(self.value, (str, bytes, dict)) or not isinstance(
            self.value, (list, tuple)
        ):
            raise TypeError("value must be a list of floats")
        if len(self.value) > 65_536:
            raise ValueError("embedding dimension is absurdly large")
        cleaned: List[float] = []
        for item in _iter_plain(self.value):
            if type(item) not in (int, float):
                raise TypeError("value must be a list of floats")
            try:
                number = float(item)
            except OverflowError:
                raise ValueError("embedding values must be finite") from None
            if not math.isfinite(number):
                raise ValueError("embedding values must be finite")
            cleaned.append(number)
        self.value = cleaned

    def is_expired(self, ttl_hours: float) -> bool:
        return _is_expired(self.created_at, ttl_hours)


class ToolCallDict(TypedDict, total=False):
    tool: str
    command: Optional[str]
    args: Optional[str]
    exit_code: Optional[int]
    duration_ms: Optional[int]
    stdout: Optional[str]
    stderr: Optional[str]


class TestRunDict(TypedDict, total=False):
    framework: str
    command: Optional[str]
    passed: bool
    duration_ms: Optional[int]
    summary: Optional[str]


class ErrorEventDict(TypedDict, total=False):
    error_type: str
    message: Optional[str]
    stack: Optional[str]
    file: Optional[str]
    line: Optional[int]


class GraphNodeDict(TypedDict, total=False):
    uuid: str
    name: str
    summary: str
    labels: List[str]
    group_id: str
    created_at: str
    deleted: bool


class GraphEdgeDict(TypedDict, total=False):
    uuid: str
    source_node_uuid: str
    target_node_uuid: str
    relationship_type: str
    fact: str
    confidence: float
