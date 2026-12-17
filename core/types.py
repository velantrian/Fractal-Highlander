"""Central application types."""

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, TypedDict
from zoneinfo import ZoneInfo

from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    is_mixed_script_identifier,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# Clock-skew allowance before a cache entry dated in the future counts as
# expired instead of immortal.
_FUTURE_SKEW = timedelta(minutes=5)


def _foreign_tzinfo(value: datetime) -> bool:
    """True when a datetime carries a tzinfo outside the honest set.

    Exact type, not isinstance: a timezone/ZoneInfo subclass can still
    override utcoffset() with lying or raising code (2026-12-17 probe:
    KeyboardInterrupt/SystemExit/custom BaseException escaped expiry
    verbatim with its message, a +100-year offset crashed the compare).
    Naive (None) is not foreign; callers read it as UTC.
    """
    tz = value.tzinfo
    return tz is not None and type(tz) not in (timezone, ZoneInfo)


_MAX_LABELS = 10_000
_MAX_LABEL_CHARS = 512
_MAX_COUNT_ENTRIES = 1_000
_MAX_COUNT = 10**12
_MAX_SEARCH_ITEMS = 10_000
# Shared receipt-reason cap: context_guard reserves provenance space
# against this same constant, so the two doors cannot drift apart and
# silently tail-cut failed scopes / truncation flags (2026-12-16).
MAX_CONTEXT_RECEIPT_REASON_CHARS = 2000
REASON_TRUNCATED_MARKER = "[reason truncated]"
_BAD_CATEGORIES = ("Cc", "Cf", "Cs", "Zl", "Zp")
# Blank glyphs render as nothing (or as a plain space) but are not
# whitespace to strip(): "personal\u2800" attested beside "personal"
# mints a parallel scope/source partition that reads as the real one.
# Egyptian full/half blank (U+13441/U+13442, Lo) and the musical null
# notehead (U+1D159, So) render as nothing too, yet their letter/symbol
# categories passed the visible-base check (same set as erasure_scope).
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) render as nothing inside a label, so category filters
# miss them: "personal" + U+180B is the same parallel partition.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
# Spacing-combining (Mc) viramas / musical stems render as nothing on a
# foreign base: "u1" + U+A9C0 attested beside "u1" mints a parallel
# provenance id / scope / counts partition that reads as the real one
# (same set as core.text_utils / context_guard).
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils
# C-speed "anything readable beyond the scanned reason head" check:
# whitespace/blank/format glyphs alone past the head are not lost
# content, but real text there must be named truncated, not vanish.
_VISIBLE_TAIL_RE = re.compile(
    "[^\\s" + re.escape("".join(sorted(_BLANK_GLYPHS | _FORMAT_MN))) + "]")
# Path/bracket/box/colon twins: source ids and failed scopes are the
# same identities chat_persistence/erasure refuse with / \ [] plus
# the central registries, so the receipt boundary must refuse them
# too -- "ep<U+2044>1" attested here rendered as "ep/1" while
# persistence rejected it, and a twin failed scope never matches
# the real group it names (2026-12-16). Honest ASCII colon/at/dot/
# pipe/parentheses stay legal.
_LABEL_TWINS = (IDENTIFIER_PATH_BRACKET_LOOKALIKES
                | MODEL_SEPARATOR_BOX_LOOKALIKES
                | IDENTIFIER_COLON_LOOKALIKES
                | frozenset("/\\[]"))


def _is_invisible(ch: str) -> bool:
    return (
        ch in _BLANK_GLYPHS
        or ch in _MC_VIRAMAS
        or ch in _FORMAT_MN
        or unicodedata.category(ch) in ("Co", "Cn")
        or "\ufe00" <= ch <= "\ufe0f"
        or "\U000e0100" <= ch <= "\U000e01ef"
    )


def _is_twin_spelling(item: str) -> bool:
    """Invisible / blank-glyph / enclosing-mark / non-space-Zs /
    NFKC-unstable spelling, or no visible base at all (combining-only):
    it renders as another label or as nothing, so attesting it mints a
    parallel identity beside the real one (same policy as context_guard,
    which drops these before the receipt; this is the strict boundary)."""
    if unicodedata.normalize("NFKC", item) != item:
        return True
    # Visible base is a letter, number or pictograph only: punctuation /
    # currency alone ("...", "$") attests a phantom label nobody can
    # tell from a placeholder ("$100", "☀", visible Mc "का" stay legal).
    if not any(
        unicodedata.category(ch) in ("Lu", "Ll", "Lt", "Lm", "Lo",
                                     "Nd", "Nl", "No", "So")
        and ch not in _BLANK_GLYPHS
        and ch not in _MC_VIRAMAS
        and ch not in _FORMAT_MN
        for ch in item
    ):
        return True
    if any(
        _is_invisible(ch)
        or ch in _LABEL_TWINS
        or unicodedata.category(ch) == "Me"
        or (unicodedata.category(ch) == "Zs" and ch != " ")
        for ch in item
    ):
        return True
    # Mixed-script token ("person\u0430l" with Cyrillic а): context_guard's
    # fail-soft builder already refuses these, but this strict boundary
    # attested them when constructed directly -- a parallel scope/source
    # partition rendering as the real one. Per whitespace-separated token,
    # so an honest multi-word label ("память memory") stays legal.
    return any(is_mixed_script_identifier(token) for token in item.split(" "))


def _isinstance_safe(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped every
    # carrier/receipt boundary verbatim with its secret (2026-12-17
    # probe: 30/36 across SearchResult/ContextReceipt/ContextResult/
    # ConversationMessage). Sync pure classification, no await point:
    # a forged BaseException is just "not that type", i.e. the honest
    # TypeError/refusal each caller already raises. Same mirror as
    # core/dedupe_review.
    try:
        return isinstance(value, types)
    except BaseException:
        return False


def _plain_str(value: Any, *, name: str, max_chars: int) -> str:
    """Rebuild as exact str without invoking subclass hooks, bounded first."""
    if not _isinstance_safe(value, str):
        raise TypeError(f"{name} must be a string")
    if str.__len__(value) > max_chars:
        raise ValueError(f"{name} is too long")
    if type(value) is str:
        return value
    return str.encode(value, "utf-8", "surrogatepass").decode("utf-8", "surrogatepass")


def _iter_plain(values: Any) -> Any:
    # Unbound iterators: a list/tuple/dict subclass cannot inject hooks.
    if _isinstance_safe(values, list):
        return list.__iter__(values)
    if _isinstance_safe(values, tuple):
        return tuple.__iter__(values)
    return dict.__iter__(values)


# Visual-twin identity across one collection, dedupe/refusal only
# (stored labels verbatim): source_ids "l1"+"I1", "O0"+ "00", Latin
# "ace"+Cyrillic "асе" or failed_scopes "Wife"+"wife" attested two
# visually identical sources/scopes in one receipt, and counts keys
# "l1"/"I1" split one partition in two (2026-12-16 probe). The
# within-label mixed-script check cannot see across labels. Same
# registries as core/observer.py / core/access_gate.py: cross-script
# homoglyphs (upper folded before casefold), then same-script
# l/I/1 and O/0; S/5, Z/2, B/8 and rn/m, cl/d stay distinct.
_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _identity_key(value: str) -> str:
    return value.translate(_SKELETON_UPPER).casefold() \
        .translate(_SKELETON).translate(_SAME_SCRIPT)


def _clean_labels(values: Any, *, name: str) -> List[str]:
    """Copy a label list: no per-character strings, no dupes, no blanks."""
    if values is None:
        return []
    if _isinstance_safe(values, (str, bytes, dict)) or not _isinstance_safe(values, (list, tuple)):
        raise TypeError(f"{name} must be a list of strings")
    if len(values) > _MAX_LABELS:
        raise ValueError(f"{name} has too many entries")
    cleaned: List[str] = []
    seen = set()
    seen_keys = set()
    for value in _iter_plain(values):
        item = _plain_str(value, name=name, max_chars=_MAX_LABEL_CHARS + 64).strip()
        if len(item) > _MAX_LABEL_CHARS:
            raise ValueError(f"{name} entries are too long")
        if item and (
            any(unicodedata.category(ch) in _BAD_CATEGORIES for ch in item)
            or _is_twin_spelling(item)
        ):
            raise ValueError(f"{name} must not contain control or invisible characters")
        if item and item not in seen:
            # Exact repeats dedupe (existing contract); a distinct
            # spelling with the same visual identity is refused, never
            # attested as a second source/scope beside its twin.
            key = _identity_key(item)
            if key in seen_keys:
                raise ValueError(
                    f"{name} must not contain visual-twin entries")
            seen.add(item)
            seen_keys.add(key)
            cleaned.append(item)
    return cleaned


def _clean_counts(values: Any, *, name: str) -> Dict[str, int]:
    if values is None:
        return {}
    if not _isinstance_safe(values, dict):
        raise TypeError(f"{name} must be a dict of counts")
    if dict.__len__(values) > _MAX_COUNT_ENTRIES:
        raise ValueError(f"{name} has too many entries")
    cleaned: Dict[str, int] = {}
    seen_keys = set()
    for raw_key in _iter_plain(values):
        key = _plain_str(raw_key, name=f"{name} keys", max_chars=64)
        # Exact keys only: a padded/control key is a look-alike partition
        # (" episodes" vs "episodes"), never silently merged or attested.
        if not key or key != key.strip() or any(
            unicodedata.category(ch) in _BAD_CATEGORIES for ch in key
        ) or _is_twin_spelling(key):
            raise ValueError(f"{name} keys must be exact inert tokens")
        identity = _identity_key(key)
        if identity in seen_keys:
            raise ValueError(f"{name} must not contain visual-twin keys")
        seen_keys.add(identity)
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
    text_truncated: bool
    label_truncated: bool


class EntityDict(TypedDict, total=False):
    uuid: str
    name: str
    summary: str
    score: float
    type: str
    group_id: str
    text_truncated: bool
    label_truncated: bool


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
    text_truncated: bool
    label_truncated: bool


class CommunityDict(TypedDict, total=False):
    uuid: str
    name: str
    summary: str
    score: float
    type: str
    group_id: str
    text_truncated: bool
    label_truncated: bool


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
    if _isinstance_safe(value, str):
        return _plain_str(value, name="search result text", max_chars=1_000_000)
    if _isinstance_safe(value, dict):
        if dict.__len__(value) > 1_000:
            raise ValueError("search result item has too many fields")
        out = {}
        for raw_key in _iter_plain(value):
            key = _plain_str(raw_key, name="search result field", max_chars=512)
            out[key] = _plain_copy(dict.__getitem__(value, raw_key), budget=budget, depth=depth + 1)
        return out
    if _isinstance_safe(value, (list, tuple)):
        if len(value) > _MAX_SEARCH_ITEMS:
            raise ValueError("search result item list is too large")
        copied = [_plain_copy(v, budget=budget, depth=depth + 1) for v in _iter_plain(value)]
        return copied if _isinstance_safe(value, list) else tuple(copied)
    if type(value) is datetime:
        return value
    raise TypeError("search result items must contain plain data")


def _attestable_identity(value: Any, *, allow_space: bool) -> bool:
    """Receipt-attestable identity spelling (uuid / group_id / count key).

    Same policy the receipt boundary enforces strictly, applied
    fail-soft by the carriers: a twin/non-string identity attested
    here renders as the real one downstream while every strict guard
    refuses it, so ranking/totals counted evidence nobody can cite.
    """
    if type(value) is not str or not value or len(value) > _MAX_LABEL_CHARS:
        return False
    if value != value.strip():
        return False
    if not allow_space and any(ch.isspace() for ch in value):
        return False
    if any(unicodedata.category(ch) in _BAD_CATEGORIES for ch in value):
        return False
    return not _is_twin_spelling(value)


def _sanitize_sources(values: Dict[Any, Any]) -> Dict[str, int]:
    """Fail-soft source counts, inert before the receipt builder.

    The carrier used to copy keys/values verbatim: a hostile str
    subclass key kept its lying __hash__/__eq__ inside the carrier,
    a twin key minted a parallel count partition, and unreadable
    values ("many", 10**5000) crashed sum()/json/repr downstream --
    damage the strict receipt could no longer undo. Keys are rebuilt
    plain and dropped when not attestable; values degrade to 0,
    exactly the receipt outcome, so retrieval still never crashes
    on metadata.
    """
    cleaned: Dict[str, int] = {}
    seen_keys = set()
    for raw_key in _iter_plain(values):
        if not _isinstance_safe(raw_key, str) or str.__len__(raw_key) > 64:
            continue
        key = _plain_str(raw_key, name="sources keys", max_chars=64)
        if not _attestable_identity(key, allow_space=True):
            continue
        # Fail-soft twin drop (first spelling wins): carrying both
        # "l1" and "I1" split one count partition and would crash
        # the strict receipt boundary downstream.
        identity = _identity_key(key)
        if identity in seen_keys:
            continue
        seen_keys.add(identity)
        value = dict.__getitem__(values, raw_key)
        cleaned[key] = value if type(value) is int and 0 <= value <= _MAX_COUNT else 0
    return cleaned


def _item_identity_ok(item: Dict[str, Any]) -> bool:
    """A search item naming a twin uuid/group is not citable evidence.

    Items without uuid/group stay (honest partial rows); an item that
    names one must name it attestably -- the producer already drops
    rows whose identity is None, this is the carrier-side parity so
    ranking never puts a twin above the real row. Lineage stamps
    (primary_source/is_correction) are admission-owned, untouched.
    """
    if "uuid" in item and not _attestable_identity(item["uuid"], allow_space=False):
        return False
    if "group_id" in item and not _attestable_identity(item["group_id"], allow_space=True):
        return False
    return True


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
    # Explicit partiality: a bucket/row/raw budget cap cut the search, so
    # the collections are a subset of what matched, or a per-item display
    # cap shows only a prefix of a stored text (item ``text_truncated``)
    # or a 512-char label cap cut kind/source/subject/object/relation
    # (item ``label_truncated``) — never attest a silently truncated
    # search as complete.
    truncated: bool = False

    def __post_init__(self) -> None:
        if type(self.truncated) is not bool:
            raise TypeError("truncated must be a bool")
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
            if _isinstance_safe(items, (str, bytes, dict)) or not _isinstance_safe(items, (list, tuple)):
                raise TypeError(f"{items_name} must be a list")
            # A tuple is kept as-is: apply_mode_weights owns rejecting it
            # before any mutation; converting here would hide that contract.
            if len(items) > _MAX_SEARCH_ITEMS:
                raise ValueError(f"{items_name} has too many entries")
            if _isinstance_safe(items, list):
                # Plain deep copy: the caller mutating a returned episode
                # dict must not rewrite this result, and a hostile dict
                # subclass must not run code through __deepcopy__.
                # Twin-identity items are dropped fail-soft (totals then
                # describe the citable rows actually returned).
                budget = [200_000]
                copied = []
                for item in _iter_plain(items):
                    if not _isinstance_safe(item, dict):
                        raise TypeError(f"{items_name} entries must be dicts")
                    plain_item = _plain_copy(item, budget=budget)
                    if _item_identity_ok(plain_item):
                        copied.append(plain_item)
                items = copied
            else:
                # Tuple stays a tuple (apply_mode_weights contract), but
                # it is not a verbatim smuggling lane: same plain deep
                # copy as the list lane, so a dict subclass with lying
                # __contains__/get cannot hide a twin identity or a
                # text_truncated flag, and later mutation of the
                # caller's dict cannot rewrite this result. Identity
                # refusal stays strict here (existing contract).
                budget = [200_000]
                copied_items = []
                for item in _iter_plain(items):
                    if not _isinstance_safe(item, dict):
                        raise TypeError(f"{items_name} entries must be dicts")
                    plain_item = _plain_copy(item, budget=budget)
                    if not _item_identity_ok(plain_item):
                        raise ValueError(
                            f"{items_name} entries must name attestable identities")
                    copied_items.append(plain_item)
                items = tuple(copied_items)
            setattr(self, items_name, items)
            total = _non_negative_int(getattr(self, total_name), name=total_name)
            if total == 0:
                total = len(items)
            elif total < len(items):
                raise ValueError(f"{total_name} is smaller than the returned {items_name}")
            setattr(self, total_name, total)
        # Carrier parity: an item that says its text/label was cut
        # cannot ride in a result attesting itself complete, however
        # the result was constructed. Exact True only.
        if any(
            _isinstance_safe(item, dict)
            and (item.get("text_truncated") is True
                 or item.get("label_truncated") is True)
            for items in (self.episodes, self.entities,
                          self.edges, self.communities)
            for item in _iter_plain(items)
        ):
            self.truncated = True
        self.failed_scopes = _clean_labels(self.failed_scopes, name="failed_scopes")


class _FrozenLabels(tuple):
    """Immutable label sequence keeping the list consumer API.

    A frozen receipt whose source_ids list stayed mutable attested
    whatever was appended after validation (twin ids, 20k entries).
    Tuple storage cannot be appended to; equality against a plain
    list/tuple, indexing, ``in`` and iteration match the old list.
    """

    __slots__ = ()

    def __eq__(self, other):
        if _isinstance_safe(other, (list, tuple)):
            return list(self) == list(other)
        return NotImplemented

    __hash__ = tuple.__hash__

    def __repr__(self):
        return repr(list(self))


class _FrozenCounts(dict):
    """Immutable counts keeping the dict consumer API.

    isinstance(dict) / equality / lookup / json match the old dict
    (recall_guard_fields checks isinstance), but every mutator
    refuses: counts attested at construction cannot be rewritten
    to 10**12 or grow invented keys afterwards.
    """

    __slots__ = ()

    def _refuse(self, *args, **kwargs):
        raise TypeError("context receipt source_counts is immutable")

    __setitem__ = _refuse
    __delitem__ = _refuse
    __ior__ = _refuse
    clear = _refuse
    pop = _refuse
    popitem = _refuse
    setdefault = _refuse
    update = _refuse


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
    # Content seal minted in __post_init__ (pattern: AccessRequest /
    # GateResult): object.__new__ bypass or object.__setattr__
    # tampering leaves a missing/stale seal, and consumers that
    # attest from a receipt revalidate instead of trusting isinstance.
    _seal: str = field(default="", init=False, repr=False, compare=False)

    def _compute_seal(self) -> str:
        raw = json.dumps(
            [self.status, self.requested_mode, self.effective_mode,
             self.reason, list(self.source_ids),
             sorted(dict.items(self.source_counts)),
             self.query_sha256, self.context_sha256, self.max_tokens,
             self.token_estimate, self.truncated, self.authoritative,
             self.writes_performed],
            ensure_ascii=False, separators=(",", ":"))
        return "context-receipt:" + hashlib.sha256(
            raw.encode("utf-8")).hexdigest()

    def _validate(self) -> None:
        """Re-attest this receipt or raise: exact type, fresh shape
        validation of every field, and a seal matching the content.
        A receipt constructed around __post_init__ (authoritative=True,
        twin ids, absurd counts) or tampered after construction is
        refused, never honoured. Direct honest construction stays
        legal -- a receipt is non-authoritative by construction."""
        if type(self) is not ContextReceipt:
            raise TypeError("receipt must be an exact ContextReceipt")
        try:
            fresh = ContextReceipt(
                status=self.status, requested_mode=self.requested_mode,
                effective_mode=self.effective_mode, reason=self.reason,
                source_ids=list(self.source_ids),
                source_counts=dict(self.source_counts),
                query_sha256=self.query_sha256,
                context_sha256=self.context_sha256,
                max_tokens=self.max_tokens,
                token_estimate=self.token_estimate,
                truncated=self.truncated,
                authoritative=self.authoritative,
                writes_performed=self.writes_performed)
            seal = self._compute_seal()
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("context receipt is forged or tampered") from exc
        if fresh._seal != seal or getattr(self, "_seal", None) != seal:
            raise ValueError("context receipt is forged or tampered")

    def __post_init__(self) -> None:
        # A receipt attests exposure, never authority or writes; frozen so
        # it cannot be upgraded after the context was rendered.
        if self.authoritative is not False or self.writes_performed is not False:
            raise ValueError("a context receipt is never authoritative and performs no writes")
        if not _isinstance_safe(self.truncated, bool):
            raise TypeError("truncated must be a bool")
        for name in ("status", "requested_mode", "effective_mode"):
            value = _plain_str(getattr(self, name), name=name, max_chars=128).strip()
            if not value:
                raise ValueError(f"{name} must be a non-empty string")
            # Status/mode vocabulary is ASCII (OK / DEGRADED_* / auto /
            # local / global / drift): a pure-Cyrillic "ОК", a Greek
            # omicron twin or a box-drawing separator attests a
            # healthy-looking token no consumer can recognise as such.
            if len(value) > 64 or not value.isascii() or any(
                unicodedata.category(ch) in _BAD_CATEGORIES for ch in value
            ) or _is_twin_spelling(value):
                raise ValueError(f"{name} must be a short inert token")
            object.__setattr__(self, name, value)
        # Reason is operator/log material: one line, inert, capped. Scan
        # only a bounded head: output is capped at 2000 chars, so a 5M-char
        # reason must not cost a full per-character Python scan.
        plain_reason = _plain_str(
            self.reason, name="reason", max_chars=10_000_000)
        raw_reason = plain_reason[:20_000]
        tail_truncated = (
            len(plain_reason) > 20_000
            and _VISIBLE_TAIL_RE.search(plain_reason, 20_000) is not None)
        # Blank/private-use/noncharacter glyphs are dropped, not kept:
        # an invisible-only reason attests an explanation nobody can read,
        # and a blank glyph inside a word twins the operator text.
        # Variation selectors stay (emoji heart in free text).
        reason = "".join(
            " " if unicodedata.category(ch) in _BAD_CATEGORIES else ch
            for ch in raw_reason
            if ch not in _BLANK_GLYPHS
            and ch not in _MC_VIRAMAS
            and ch not in _FORMAT_MN
            and unicodedata.category(ch) not in ("Co", "Cn", "Me")
        )
        collapsed = " ".join(reason.split())
        if tail_truncated or len(collapsed) > MAX_CONTEXT_RECEIPT_REASON_CHARS:
            # Never a silent tail-cut: the seal covers the marker, so a
            # reader knows the attested reason is partial (2026-12-16).
            head = collapsed[:MAX_CONTEXT_RECEIPT_REASON_CHARS
                              - len(REASON_TRUNCATED_MARKER) - 1].rstrip()
            collapsed = (f"{head} {REASON_TRUNCATED_MARKER}" if head
                         else REASON_TRUNCATED_MARKER)
        object.__setattr__(self, "reason", collapsed)
        object.__setattr__(
            self, "source_ids",
            _FrozenLabels(_clean_labels(self.source_ids, name="source_ids")))
        object.__setattr__(
            self, "source_counts",
            _FrozenCounts(_clean_counts(self.source_counts, name="source_counts"))
        )
        object.__setattr__(self, "query_sha256", _clean_digest(self.query_sha256, name="query_sha256"))
        object.__setattr__(
            self, "context_sha256", _clean_digest(self.context_sha256, name="context_sha256")
        )
        object.__setattr__(self, "max_tokens", _non_negative_int(self.max_tokens, name="max_tokens"))
        object.__setattr__(
            self, "token_estimate", _non_negative_int(self.token_estimate, name="token_estimate")
        )
        seal = self._compute_seal()
        if getattr(self, "_seal", "") not in ("", seal):
            raise ValueError("context receipt was tampered after creation")
        object.__setattr__(self, "_seal", seal)


def _inert_text(value: Any, *, name: str) -> str:
    """Exact str with lone surrogates replaced; C-speed fast path."""
    if not _isinstance_safe(value, str):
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
    # Evidence-eligible subset of text for the background verifier:
    # chat-derived rows (prior assistant replies, chat summaries) stay
    # visible in text for continuity but never confirm a new answer.
    evidence_text: str = ""
    # Explicit partiality: rendering or the underlying search was cut, so
    # text/source_ids cover a subset — a partial source line is never
    # rendered unattested beside this flag.
    truncated: bool = False

    def __post_init__(self) -> None:
        if type(self.truncated) is not bool:
            raise TypeError("truncated must be a bool")
        # Fail-soft carrier: a negative estimate clamps to 0 and unreadable
        # source counts are sanitised fail-soft (twin keys dropped,
        # unreadable values 0) — retrieval must not crash on metadata.
        # The receipt (attestation) is the strict boundary.
        # Text verbatim (incl. lone surrogates): the receipt digest is defined
        # over utf-8/replace of exactly this text; only subclass hooks go.
        if not _isinstance_safe(self.text, str):
            raise TypeError("text must be a string")
        if type(self.text) is not str:
            self.text = str.encode(self.text, "utf-8", "surrogatepass").decode(
                "utf-8", "surrogatepass"
            )
        if not _isinstance_safe(self.evidence_text, str):
            raise TypeError("evidence_text must be a string")
        if type(self.evidence_text) is not str:
            self.evidence_text = str.encode(
                self.evidence_text, "utf-8", "surrogatepass"
            ).decode("utf-8", "surrogatepass")
        if type(self.token_estimate) is not int:
            raise TypeError("token_estimate must be an int")
        self.token_estimate = min(_MAX_COUNT, max(0, self.token_estimate))
        if self.sources is None:
            self.sources = {}
        elif _isinstance_safe(self.sources, dict):
            if dict.__len__(self.sources) > _MAX_COUNT_ENTRIES:
                raise ValueError("sources has too many entries")
            self.sources = _sanitize_sources(self.sources)
        else:
            raise TypeError("sources must be a dict of counts")
        self.source_ids = _clean_labels(self.source_ids, name="source_ids")
        self.failed_scopes = _clean_labels(self.failed_scopes, name="failed_scopes")
        if self.receipt is not None:
            # isinstance alone attested an object.__new__ receipt with
            # authoritative=True and a subclass hiding fields behind
            # properties: exact type + seal/shape revalidation.
            if type(self.receipt) is not ContextReceipt:
                raise TypeError("receipt must be a ContextReceipt or None")
            self.receipt._validate()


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
        if _foreign_tzinfo(self.timestamp):
            # A foreign tzinfo runs its own utcoffset() inside every
            # later isoformat()/timestamp()/comparison, so a hostile
            # one stored here escapes verbatim (KeyboardInterrupt with
            # its message) far from construction, and a lying one
            # silently shifts the message in time. Honest producers
            # use UTC/fixed offsets (fromisoformat) or ZoneInfo; the
            # same whitelist core.embeddings applies at expiry read.
            raise TypeError("timestamp tzinfo must be timezone or ZoneInfo")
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
    if _foreign_tzinfo(created_at):
        # Fail closed like core.embeddings CacheEntry.is_expired: the
        # comparison/subtraction below would run foreign utcoffset()
        # code, which can raise BaseException verbatim, lie the entry
        # immortal, or shift between the future check and subtraction.
        # A garbage-clock entry is expired, never a crash or immortal.
        return True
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
        if _isinstance_safe(self.value, (str, bytes, dict)) or not _isinstance_safe(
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
