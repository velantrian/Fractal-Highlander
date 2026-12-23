"""
Embedding Service with LRU Cache and TTL

Provides cached embeddings with automatic expiration and size limits.
"""

import asyncio
import hashlib
import json
import logging
import math
import os
import tempfile
import time
import unicodedata
import weakref
from itertools import islice
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from typing import Dict, List, Optional

from openai import AsyncOpenAI
from dotenv import load_dotenv

from core.cancellation import cancel_requests, note_outer_cancellation
from core.driver_bounds import bounded_await
from core.text_utils import (
    MC_VIRAMA_GLYPHS,
    safe_type_name,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit,
    fold_seen_lookalikes,
    is_mixed_script_identifier, strict_json_float,
)
from core.config import get_config

load_dotenv()
logger = logging.getLogger(__name__)


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, 8/8 raw sites) escaped
    # verbatim with its message -- losing an already-saved cache
    # result, breaking save()/load "never raises" containment, and
    # crashing get_async_client() instead of returning None. Same
    # guard as core.memory_ops/api.jobs/knowledge.ingest. The logger
    # call itself is sync with no await point, so no genuine
    # cancellation is swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001 - log never masks outcome
        pass


MAX_EMBEDDING_DIM = 100_000
# Ceilings mirror core.config (cache 50k / TTL 8760h / embedding text
# 100k chars): the config path was bounded, but direct construction and
# direct calls were not — ttl_hours=1e308 crashed is_expired with
# OverflowError, a 5M-char text and a 5,000-text batch (40 concurrent
# provider calls) went straight through, and a newline-bearing model
# name forged log lines.
MAX_CACHE_SIZE = 50_000
MAX_TTL_HOURS = 8_760
MAX_EMBEDDING_TEXT_CHARS = 100_000
MAX_EMBEDDING_BATCH = 10_000
MAX_CACHE_FILE_BYTES = 1_000_000_000
MAX_KEY_CHARS = 1_024
MAX_MODEL_CHARS = 256
_BATCH_CONCURRENCY = 4
# One provider fan-out bound for single + batch paths together: 60
# concurrent get_embedding misses previously opened 60 simultaneous
# provider calls (only the batch path was semaphore-bounded), and two
# parallel batches each got their own 4. Chunk payload is bounded by
# chars as well as count: 128 x ~100k-char texts went out as one
# ~12.8M-char provider payload (caps allowed 1e9 chars per batch).
_PROVIDER_CONCURRENCY = 4
MAX_BATCH_CHUNK_CHARS = 262_144
# Provider bound (mirrors core.llm DEFAULT_TIMEOUT_SECONDS): the SDK
# default read timeout is 600s with retries, so one hung chunk held a
# batch semaphore slot for ~30 minutes with no internal bound.
PROVIDER_TIMEOUT_SECONDS = 120.0


# Blank glyphs Unicode classes as letters/symbols, Mc viramas that
# render as nothing alone, and private-use/unassigned codepoints:
# "text-emb" + U+2800/U+E000/U+A9C0 minted a parallel model partition
# (splitting the per-model dimension binding) rendering as the honest
# model, and a punctuation-only model/key ("...", "...|...") attested
# a phantom identity no reader can name.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
# Egyptian full/half blank (Lo) / musical null notehead (So)
# render as nothing too (probed 2026-12-16: "text-emb"+blank
# was an inert model, a blank alone visible embedding text).
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _cache_no_dup_keys(pairs):
    # json.load is last-wins: a cache file carrying a poisoned first
    # vector and an honest second one under the same key (or a dup
    # "embedding" inside an entry) loaded the second while a
    # first-wins reader sees the poison (probe 2026-12-17, same class
    # as observer_stage_log/settlement). Ambiguous cache = corrupt
    # cache; _ensure_loaded already fails closed to an empty cache.
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r} in embedding cache")
        obj[key] = value
    return obj


def _cache_parse_float(literal):
    # 1e-999 underflowed to 0.0 and silently zeroed a vector
    # component; 1e999 overflowed to inf (probe 2026-12-17).
    # Per-entry contract kept (as for NaN): the bad entry is
    # skipped by vector validation, honest neighbours survive --
    # so out-of-range literals become NaN here, not a whole-file
    # refusal and never a silently re-meant 0.0.
    try:
        return strict_json_float(literal)
    except ValueError:
        return float("nan")

# NaN/Infinity constants stay parseable here on purpose: the per-entry
# vector validation already skips such entries while honest neighbours
# survive (test_poisoned_cache_file_entries_are_skipped); refusing the
# whole file would break that contract for no integrity gain.


def _has_visible_base(value: str) -> bool:
    # Letter/digit only: "|" is Sm, so "...|..." passed an LNS check
    # on its separator alone; a model/key must name something.
    return any(
        ch not in _BLANK_GLYPHS
        and unicodedata.category(ch)[0] in "LN"
        for ch in value
    )


def _inert(value: str) -> bool:
    """No whitespace/control/invisible chars in an identifier (plain str).

    Visible twins count too: a Cyrillic ``е`` in "tеxt-embedding", a
    fraction slash, lenticular brackets or a box/block separator each
    minted a parallel model partition splitting the per-model
    dimension binding while rendering as the honest model. The
    mixed-script/fold check runs per alphanumeric token so an honest
    pure-Cyrillic model beside a Latin fingerprint in a cache key
    stays legal; only a token that itself mixes confusable scripts
    (or carries an exotic look-alike letter) is refused.
    """
    # Separator/dot/digit twins (probed 2026-12-16): "gpt"+U+2010+"5",
    # "gpt"+U+2027+"5", "gpt"+Arabic-Indic digit, "openai"+U+00A6+"gpt"
    # and "gpt"+U+02CD+"5" each minted a parallel model partition
    # beside the honest spelling; central registries, as elsewhere.
    if has_identifier_dot_lookalike(value) \
            or has_non_ascii_decimal_digit(value):
        return False
    if not (
        unicodedata.normalize("NFKC", value) == value
        and _has_visible_base(value)
        and not any(
            ch.isspace()
            or ch in "[]"
            or ch in _BLANK_GLYPHS
            or ch in _MC_VIRAMAS
            or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
            or ch in IDENTIFIER_COLON_LOOKALIKES
            or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
            or ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
            or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
            or unicodedata.category(ch)
            in ("Cc", "Cf", "Co", "Cn", "Cs", "Zl", "Zp", "Mn", "Me")
            for ch in value
        )
    ):
        return False
    token = []
    for ch in value + "\0":
        if ch.isalnum():
            token.append(ch)
            continue
        if token:
            word = "".join(token)
            if is_mixed_script_identifier(word) \
                    or fold_seen_lookalikes(word) != word:
                return False
            token = []
    return True


def _real_isinstance(value, types) -> bool:
    # isinstance consults a hostile __class__ property, which escaped
    # verbatim (RuntimeError/KeyboardInterrupt/SystemExit/custom
    # BaseException + secret, 2026-12-17 probe HOLES=24/26) past the
    # except-TypeError arm below and through get_embedding's sync
    # prelude. Classify by real type; never consult __class__.
    return issubclass(type(value), types)


def _plain_str(value, max_chars: int, what: str) -> str:
    """Stored content of a str as an exact plain str, capped before copy.

    A str subclass can lie in __len__/__iter__/strip() (a 200k key with
    spaces attested as "clean", an EqStr key with forged hash/eq opened
    another entry); base-class length + encode/decode rebuild reads only
    what is actually stored.
    """
    # A __class__=str spoof passes isinstance but str.__len__ raises a
    # raw TypeError naming the foreign type; refuse cleanly instead.
    try:
        if not _real_isinstance(value, str) or str.__len__(value) > max_chars:
            raise ValueError(f"{what} must be a bounded string")
        if type(value) is str:
            return value
        return str.encode(value, "utf-8", "surrogatepass").decode(
            "utf-8", "surrogatepass")
    except TypeError:
        raise ValueError(f"{what} must be a bounded string")


def _validate_vector(embedding) -> List[float]:
    """A cacheable vector: non-empty list/tuple of finite real numbers.

    NaN/inf/bool/str elements used to be stored verbatim: NaN and Infinity
    were written to disk as invalid JSON and reloaded as poisoned vectors
    that every later lookup returned as a hit. Reject, never coerce text.
    """
    # Exact container/element types: a list subclass __iter__ invented a
    # vector over empty storage and a float subclass __float__ attested
    # 999.0 over stored 0.0.
    if type(embedding) not in (list, tuple) or not embedding \
            or len(embedding) > MAX_EMBEDDING_DIM:
        raise ValueError("embedding must be a non-empty list of numbers")
    out = []
    for x in embedding:
        if type(x) not in (int, float):
            raise ValueError("embedding elements must be finite numbers")
        try:
            value = float(x)  # huge int -> OverflowError, not a crash
        except OverflowError:
            raise ValueError("embedding elements must be finite numbers")
        if not math.isfinite(value):
            raise ValueError("embedding elements must be finite numbers")
        out.append(value)
    if not any(out):
        # An all-zero vector is semantically meaningless (cosine
        # undefined) yet indexable: a poisoned cache entry or provider
        # glitch attested it as a real embedding.
        raise ValueError("embedding must not be the zero vector")
    return out


def _majority_dim_filter(vectors):
    """One model, one dimension: keep strict-majority size, else None.

    A tie fails closed (all None): guessing which size is real would
    attest vectors that cannot share an index with the others.
    """
    dims = [len(v) for v in vectors if v is not None]
    if len(set(dims)) <= 1:
        return vectors
    # Counter, not dims.count per distinct dim: distinct-dimension
    # input was quadratic (8,000 dims ~0.86s on the event loop).
    counts = Counter(dims)
    majority, majority_n = counts.most_common(1)[0]
    if majority_n * 2 <= len(dims):
        return [None] * len(vectors)
    return [v if v is not None and len(v) == majority else None
            for v in vectors]


def _model_of_key(key: str):
    """Model part of an emb2-<sha256>|model cache key, else None."""
    if "|" not in key:
        return None
    model = key.rsplit("|", 1)[1]
    return model or None


def _validate_key(key) -> str:
    plain = _plain_str(key, MAX_KEY_CHARS, "cache key")
    # At most one "|" with both sides named: "abc|a|b" bound its
    # dimension partition to "b" alone, colliding with model "b",
    # and "abc|"/"|model" attested a half-empty identity.
    if not plain or not _inert(plain) or plain.count("|") > 1 \
            or plain.startswith("|") or plain.endswith("|"):
        raise ValueError("cache key must be a bounded inert string")
    return plain


@dataclass
class CacheEntry:
    """Cache entry with creation timestamp for TTL."""
    embedding: List[float]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def is_expired(self, ttl_hours: int) -> bool:
        """Check if entry has expired (fail closed on garbage TTL/clock)."""
        if type(ttl_hours) not in (int, float) \
                or not math.isfinite(ttl_hours) or ttl_hours <= 0 \
                or ttl_hours > MAX_TTL_HOURS:
            return True
        if type(self.created_at) is not datetime:
            return True  # garbage/subclass timestamp is expired, never a crash
        # A foreign tzinfo can lie/sleep in utcoffset between the future
        # check and the subtraction; honest producers use UTC/fixed
        # offsets (fromisoformat) or ZoneInfo.
        if self.created_at.tzinfo is not None and type(
                self.created_at.tzinfo) not in (timezone, ZoneInfo):
            return True
        now = datetime.now(timezone.utc)
        created = self.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        # A future-dated entry (hand-edited file, clock jump) must not be
        # immortal: beyond a small skew allowance it counts as expired.
        if created > now + timedelta(minutes=5):
            return True
        return (now - created) > timedelta(hours=ttl_hours)


class EmbeddingCache:
    """
    LRU Cache with TTL for embeddings.
    
    Features:
    - Maximum size limit (LRU eviction)
    - TTL-based expiration
    - Persistent storage to disk
    - Thread-safe async operations
    """
    
    def __init__(
        self,
        max_size: int = 10000,
        ttl_hours: int = 168,  # 7 days
        cache_file: Optional[Path] = None
    ):
        # Exact types: an int subclass with lying comparisons stored
        # max_size=10**9 past the ceiling.
        if type(max_size) is not int or not 1 <= max_size <= MAX_CACHE_SIZE:
            raise ValueError("max_size must be an integer in 1..50000")
        if type(ttl_hours) not in (int, float) \
                or not math.isfinite(ttl_hours) or ttl_hours <= 0 \
                or ttl_hours > MAX_TTL_HOURS:
            raise ValueError("ttl_hours must be finite in (0, 8760]")
        self.max_size = max_size
        self.ttl_hours = ttl_hours
        self.cache_file = cache_file or Path(__file__).parent.parent / ".embedding_cache.json"
        
        # OrderedDict for LRU behavior
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = asyncio.Lock()
        self._load_lock = asyncio.Lock()
        self._loaded = False
        self._dirty = False
        self._save_counter = 0
        self._generation = 0  # bumped on every mutation; guards dirty-clearing
        self._last_save_at = 0.0
        self._save_lock = asyncio.Lock()  # serialises whole-file writes
        self._background_saves: set = set()  # removal saves surviving cancel
        # Per-model vector dimension: a wrong-dimension entry (poisoned
        # cache file, provider glitch) used to be attested as a hit and
        # reached the vector index beside real vectors of another size.
        # Learned from a strict majority on load / first store, and the
        # provider (authoritative set) overrides a poisoned majority.
        self._model_dims: Dict[str, int] = {}
        
        # Stats
        self.hits = 0
        self.misses = 0
    
    def _load_from_disk(self):
        """Read/validate the snapshot (runs in a thread, no lock held).

        The snapshot is written LRU oldest->newest, so scanning it
        backwards and stopping once max_size rows are retained keeps
        the newest entries without validating the whole file: a
        200k-row file at max_size=10 previously validated every row
        under the lock on the event loop (~6.4s blocked) and logged
        "Loaded 200000" for a 10-entry cache. Expired/corrupt rows in
        the tail continue the backward scan, so they never crowd out
        older valid rows. Returns (retained OrderedDict, expired).
        """
        self._heal_bounds()
        retained = OrderedDict()
        expired_count = 0
        if not self.cache_file.exists():
            return retained, expired_count
        if self.cache_file.stat().st_size > MAX_CACHE_FILE_BYTES:
            # A hand-planted multi-GB file must not be json.load-ed
            # whole into RAM before any entry bound can apply.
            _safe_log("warning", "Embedding cache file too large; ignoring it")
            return retained, expired_count
        with open(self.cache_file, 'r', encoding='utf-8') as f:
            data = json.load(f, object_pairs_hook=_cache_no_dup_keys,
                             parse_float=_cache_parse_float)
        if not isinstance(data, dict):
            return retained, expired_count
        now = datetime.now(timezone.utc)
        collected = []  # newest first
        for key, value in reversed(list(data.items())):
            if len(collected) >= self.max_size:
                break
            # One corrupt entry must not poison the whole cache.
            try:
                key = _validate_key(key)
                if isinstance(value, list):
                    entry = CacheEntry(embedding=_validate_vector(value))
                elif isinstance(value, dict):
                    # Central contract: bare fromisoformat attested
                    # twin created_at spellings ("-00:00", "+00:60")
                    # from a hand-edited cache file (2026-12-16).
                    # Naive still means UTC; garbage skips the entry.
                    from core.datetime_utils import normalize_dt
                    raw_created = value.get('created_at', now.isoformat())
                    created_at = normalize_dt(raw_created) \
                        if type(raw_created) is str else None
                    if created_at is None:
                        raise ValueError("invalid created_at")
                    entry = CacheEntry(
                        embedding=_validate_vector(value['embedding']),
                        created_at=created_at)
                else:
                    continue
            except Exception:
                continue
            if entry.is_expired(self.ttl_hours):
                expired_count += 1
                continue
            collected.append((key, entry))
        for key, entry in reversed(collected):
            retained[key] = entry
            retained.move_to_end(key)
        return retained, expired_count

    async def _ensure_loaded(self):
        """Load cache from disk if not already loaded.

        IO/validation runs in a thread under a dedicated load lock:
        neither the event loop nor the cache lock is held while a
        large snapshot is parsed, and concurrent first callers share
        one load instead of racing installs.
        """
        if self._loaded:
            return
        async with self._load_lock:
            if self._loaded:
                return
            try:
                retained, expired_count = await asyncio.to_thread(
                    self._load_from_disk)
            except Exception as e:
                _safe_log("warning", 
                    "Failed to load embedding cache: %s", safe_type_name(e))
                retained, expired_count = OrderedDict(), 0
            async with self._lock:
                self._ensure_container()
                for key, entry in retained.items():
                    if key not in self._cache:
                        self._cache[key] = entry
                        self._cache.move_to_end(key)
                evicted_models = []
                while len(self._cache) > self.max_size:
                    evicted_models.append(
                        _model_of_key(self._cache.popitem(last=False)[0]))
                self._prune_dims_for(evicted_models)
                self._learn_dims_from_contents()
                self._loaded = True
            if retained:
                _safe_log("info", 
                    f"Loaded {len(retained)} embeddings from cache "
                    f"(expired: {expired_count}, max: {self.max_size})")

    async def get(self, key: str) -> Optional[List[float]]:
        """
        Get embedding from cache.
        
        Args:
            key: Cache key (emb2-<sha256>|model)
            
        Returns:
            Embedding list or None if not found/expired
        """
        key = _validate_key(key)
        await self._ensure_loaded()

        async with self._lock:
            self._ensure_container()
            if key not in self._cache:
                self.misses += 1
                return None

            entry = self._cache[key]

            # Revalidate on read: an entry mutated in place (NaN/inf
            # vector, evil list, foreign object) must not be attested
            # as a hit just because set() once validated it.
            try:
                if type(entry) is not CacheEntry:
                    raise ValueError("foreign cache entry")
                vector = _validate_vector(entry.embedding)
                if not self._dim_ok(key, len(vector)):
                    raise ValueError("dimension mismatch for model")
            except ValueError:
                del self._cache[key]
                self._prune_dims_for([_model_of_key(key)])
                self.misses += 1
                self._dirty = True
                self._generation += 1
                return None
            if entry.is_expired(self.ttl_hours):
                del self._cache[key]
                self._prune_dims_for([_model_of_key(key)])
                self.misses += 1
                self._dirty = True
                self._generation += 1
                return None

            # Move to end for LRU
            self._cache.move_to_end(key)
            self.hits += 1
            return vector
    
    async def set(self, key: str, embedding: List[float],
                  authoritative: bool = False):
        """
        Store embedding in cache.
        
        Args:
            key: Cache key
            embedding: Embedding vector
        """
        key = _validate_key(key)
        vector = _validate_vector(embedding)
        await self._ensure_loaded()

        async with self._lock:
            self._ensure_container()
            model = _model_of_key(key)
            if model is not None:
                expected = self._model_dims.get(model)
                if expected is None:
                    self._model_dims[model] = len(vector)
                elif expected != len(vector):
                    if not authoritative:
                        raise ValueError(
                            "embedding dimension mismatch for model")
                    # Provider is the source of truth: a poisoned
                    # majority must not lock out real vectors. Adopt
                    # the provider dimension and evict mismatched rows.
                    self._model_dims[model] = len(vector)
                    for other in [k for k in self._cache
                                  if _model_of_key(k) == model]:
                        entry = self._cache[other]
                        try:
                            dim = len(_validate_vector(entry.embedding)) \
                                if type(entry) is CacheEntry else -1
                        except ValueError:
                            dim = -1
                        if dim != len(vector):
                            del self._cache[other]
            # Updating an existing key must not evict an innocent entry.
            evicted_models = []
            if key not in self._cache:
                while len(self._cache) >= self.max_size and self._cache:
                    evicted_models.append(
                        _model_of_key(self._cache.popitem(last=False)[0]))
            self._cache[key] = CacheEntry(embedding=vector)
            self._prune_dims_for(evicted_models)
            self._cache.move_to_end(key)
            self._dirty = True
            self._generation += 1
            self._save_counter += 1
            # The whole-file rewrite is O(cache size): 2,000 x 1536 floats
            # measured ~3.3 s / 28 MB. Doing it synchronously under the lock
            # every 10 sets froze the event loop; throttle auto-saves and
            # write off-loop (explicit save() always writes).
            due = (
                self._save_counter >= 10
                and time.monotonic() - self._last_save_at >= 30.0
            )
            if due:
                self._save_counter = 0
        if due:
            await self.save()

    def _heal_bounds(self) -> None:
        """Mutated bounds are healed, never attested or obeyed.

        max_size=10**9 stored by direct assignment disabled LRU
        eviction entirely (unbounded growth) and stats() attested it
        beside ttl_hours=inf. ttl itself stays fail-closed in
        is_expired; only its stats display is healed.
        """
        if type(self.max_size) is not int:
            self.max_size = 10_000
        else:
            self.max_size = min(max(self.max_size, 1), MAX_CACHE_SIZE)
        if type(self._model_dims) is not dict:
            self._model_dims = {}

    def _ensure_container(self) -> None:
        """A mutated _cache (foreign mapping with lying len/items) is
        reset, never attested; call under _lock where possible."""
        self._heal_bounds()
        if type(self._cache) is not OrderedDict:
            self._cache = OrderedDict()
            self._dirty = True
            self._generation += 1

    def _prune_dims_for(self, models) -> None:
        """Forget dims of models with no cached rows left.

        _model_dims grew one entry per model ever seen (200 entries
        beside a 3-entry cache) and a stale binding refused an honest
        new dimension after every row of that model was evicted.
        Call under _lock after evictions/deletions.
        """
        wanted = {m for m in models
                  if m is not None and m in self._model_dims}
        if not wanted:
            return
        present = set()
        for key in self._cache:
            model = _model_of_key(key) if type(key) is str else None
            if model in wanted:
                present.add(model)
                if present == wanted:
                    break
        for model in wanted - present:
            del self._model_dims[model]

    def _learn_dims_from_contents(self) -> None:
        """Establish per-model dims by strict majority of loaded rows.

        A tie establishes nothing: guessing would evict honest rows.
        Minority-dimension rows are evicted lazily on get/snapshot.
        """
        counts: Dict[str, Dict[int, int]] = {}
        for key, entry in list(self._cache.items()):
            model = _model_of_key(key) if type(key) is str else None
            if model is None or type(entry) is not CacheEntry:
                continue
            try:
                dim = len(_validate_vector(entry.embedding))
            except ValueError:
                continue
            counts.setdefault(model, {})[dim] = \
                counts.setdefault(model, {}).get(dim, 0) + 1
        for model, by_dim in counts.items():
            total = sum(by_dim.values())
            dim, n = max(by_dim.items(), key=lambda kv: kv[1])
            if n * 2 > total:
                self._model_dims[model] = dim

    def _dim_ok(self, key: str, dim: int) -> bool:
        model = _model_of_key(key)
        if model is None:
            return True
        expected = self._model_dims.get(model)
        return expected is None or expected == dim

    @staticmethod
    def _build_snapshot(items, model_dims):
        """Validate copied items -> (data, invalid [(key, entry)]).

        Pure: runs in a thread, no lock held. Validating 3,000 x 1536
        under _lock froze the loop ~0.79s per save; a foreign tzinfo
        also raised raw RuntimeError out of isoformat (utcoffset lie),
        crashing save instead of evicting the mutated entry.
        """
        data = {}
        invalid = []
        for key, entry in items:
            try:
                plain_key = _validate_key(key)
                if type(entry) is not CacheEntry or type(
                        entry.created_at) is not datetime:
                    raise ValueError("foreign cache entry")
                if entry.created_at.tzinfo is not None and type(
                        entry.created_at.tzinfo) not in (timezone, ZoneInfo):
                    raise ValueError("foreign tzinfo")
                vector = _validate_vector(entry.embedding)
                model = _model_of_key(plain_key)
                expected = model_dims.get(model) if model else None
                if expected is not None and expected != len(vector):
                    raise ValueError("dimension mismatch for model")
            except ValueError:
                invalid.append((key, entry))
                continue
            data[plain_key] = {
                'embedding': vector,
                'created_at': entry.created_at.isoformat(),
            }
        return data, invalid

    def _snapshot(self):
        """Serializable copy + generation (call under _lock)."""
        self._ensure_container()
        data, invalid = self._build_snapshot(
            list(self._cache.items()), dict(self._model_dims))
        for key, entry in invalid:
            if self._cache.get(key) is entry:
                del self._cache[key]
                self._dirty = True
                self._generation += 1
        self._prune_dims_for(
            [_model_of_key(k) if type(k) is str else None
             for k, _ in invalid])
        return data, self._generation

    def _write_snapshot(self, data) -> None:
        # Atomic + symlink-safe: a planted cache.json.tmp symlink made
        # open('w') overwrite its victim before os.replace. mkstemp
        # creates an exclusive random sibling; replace swaps the link
        # itself, never its target.
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.cache_file.parent),
            prefix=self.cache_file.name + '.', suffix='.tmp')
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False,
                          separators=(',', ':'), allow_nan=False)
            os.replace(tmp_name, self.cache_file)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    async def save(self):
        """Save cache to disk (validated+serialised in a thread)."""
        async with self._save_lock:
            async with self._lock:
                if not self._dirty:
                    return
                self._ensure_container()
                items = list(self._cache.items())
                model_dims = dict(self._model_dims)
                generation = self._generation
            def _build_and_write():
                data, invalid = self._build_snapshot(items, model_dims)
                self._write_snapshot(data)
                return data, invalid
            try:
                data, invalid = await asyncio.to_thread(_build_and_write)
            except Exception as e:
                _safe_log("warning", "Failed to save embedding cache: %s", safe_type_name(e))
                return
            async with self._lock:
                self._ensure_container()
                for key, entry in invalid:
                    # Evict only the exact mutated object; a fresh
                    # honest row stored meanwhile stays.
                    if self._cache.get(key) is entry:
                        del self._cache[key]
                self._prune_dims_for(
                    [_model_of_key(k) if type(k) is str else None
                     for k, _ in invalid])
                self._last_save_at = time.monotonic()
                if self._generation == generation:
                    # Disk already excludes the invalid rows.
                    self._dirty = False
            _safe_log("debug", f"Saved {len(data)} embeddings to cache")

    async def _save_after_removal(self):
        """Persist a removal even if the caller is cancelled meanwhile.

        The in-memory removal already happened; a plain ``await
        save()`` cancelled while queued behind an in-flight save left
        memory cleared but the old snapshot on disk, so the cleared
        rows resurrected on restart (2026-12-16 probe). The save runs
        shielded and tracked: caller cancellation still propagates at
        once, but the queued save then writes the post-removal
        snapshot after the in-flight one. save() itself never raises
        for write failures (logged, dirty kept), so the background
        completion only needs its exception consumed.
        """
        task = asyncio.ensure_future(self.save())
        background = getattr(self, "_background_saves", None)
        if type(background) is not set:
            background = self._background_saves = set()
        background.add(task)

        def _consume(done):
            background.discard(done)
            try:
                if not asyncio.Task.cancelled(done):
                    asyncio.Task.exception(done)
            except BaseException:
                pass

        task.add_done_callback(_consume)
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.cancelled():
                note_outer_cancellation()
            current = asyncio.current_task()
            if current is not None and cancel_requests(current) > 0:
                raise
            # The save task cancelled itself; the removal stands in
            # memory and dirty stays set for the next save.
            _safe_log("warning", 
                "Embedding cache save after removal cancelled itself")

    async def clear(self):
        """Clear all cache entries."""
        await self._ensure_loaded()
        async with self._lock:
            self._ensure_container()
            self._cache.clear()
            self._model_dims = {}
            self._dirty = True
            self._generation += 1
        await self._save_after_removal()
    
    async def cleanup_expired(self) -> int:
        """
        Remove expired entries.
        
        Returns:
            Number of entries removed
        """
        await self._ensure_loaded()
        async with self._lock:
            self._ensure_container()
            expired_keys = [
                key for key, entry in self._cache.items()
                if type(entry) is not CacheEntry
                or entry.is_expired(self.ttl_hours)
            ]
            
            for key in expired_keys:
                del self._cache[key]
            self._prune_dims_for(
                [_model_of_key(k) if type(k) is str else None
                 for k in expired_keys])

            if expired_keys:
                self._dirty = True
                self._generation += 1

        if expired_keys:
            await self._save_after_removal()
        return len(expired_keys)
    
    def stats(self) -> Dict:
        """Get cache statistics (mutated counters/container not attested)."""
        self._ensure_container()
        if type(self.hits) is not int or self.hits < 0:
            self.hits = 0
        if type(self.misses) is not int or self.misses < 0:
            self.misses = 0
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": f"{hit_rate:.1f}%",
            "ttl_hours": self.ttl_hours if (
                type(self.ttl_hours) in (int, float)
                and math.isfinite(self.ttl_hours)
                and 0 < self.ttl_hours <= MAX_TTL_HOURS) else None
        }


# Global instances
_aclient: Optional[AsyncOpenAI] = None
# Digest of the OPENAI_* identity _aclient was built from (never the key
# itself), mirroring core.llm (22:10 cycle): a rotated/revoked key or a
# changed endpoint/org/project must not keep attesting the previous
# client as the configured one -- embedding traffic would keep flowing
# under the old credential/scope (2026-12-16 probe: rotation, removal,
# invalid/dirty-after-valid, base_url/org/project change and dirty scope
# all returned the stale singleton built once from the lru-cached
# config; llm and graphiti_client already guard their identity).
_aclient_identity: Optional[str] = None
_cache: Optional[EmbeddingCache] = None


def _cache_bound_from_env(name: str, default: int, ceiling: int) -> int:
    """One cache bound, re-read fresh from env (never lru-cached config).

    Mirrors core.config CacheSettings bounds (1..ceiling). Strict ASCII
    digits only: int() would also accept underscores and non-ASCII Nd
    digits, spellings the config path never attested. A set-but-invalid
    value refuses without echoing it, instead of silently keeping the
    previous bound (2026-12-16 probe: shrink/removal/invalid all left
    the singleton built once from get_config() untouched).
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    text = raw.strip(" \t\r\n")
    if text.startswith("+"):
        text = text[1:]
    if not text or not all("0" <= ch <= "9" for ch in text):
        raise ValueError(f"{name} must be an integer in 1..{ceiling}")
    value = int(text)
    if not 1 <= value <= ceiling:
        raise ValueError(f"{name} must be an integer in 1..{ceiling}")
    return value


def _get_cache() -> EmbeddingCache:
    """Cache instance honouring the CURRENT env bounds.

    Bounds are re-read on every call, like the OPENAI_* identity above:
    an operator shrinking EMBEDDING_CACHE_MAX_SIZE/TTL (disk pressure,
    retention) must take effect in the running process, not at restart,
    and stats() must not attest bounds nobody configured any more.
    Shrinking evicts LRU excess at once and marks dirty so the smaller
    snapshot reaches disk; entries themselves survive a bound change.
    """
    global _cache
    max_size = _cache_bound_from_env(
        "EMBEDDING_CACHE_MAX_SIZE", 10_000, MAX_CACHE_SIZE)
    ttl_hours = _cache_bound_from_env(
        "EMBEDDING_CACHE_TTL_HOURS", 168, MAX_TTL_HOURS)
    if type(_cache) is not EmbeddingCache:
        _cache = EmbeddingCache(max_size=max_size, ttl_hours=ttl_hours)
        return _cache
    if _cache.max_size != max_size or _cache.ttl_hours != ttl_hours:
        _cache.max_size = max_size
        _cache.ttl_hours = ttl_hours
        _cache._ensure_container()
        evicted = []
        while len(_cache._cache) > max_size:
            evicted.append(_cache._cache.popitem(last=False)[0])
        if evicted:
            _cache._prune_dims_for(
                [_model_of_key(k) if type(k) is str else None
                 for k in evicted])
            _cache._dirty = True
            _cache._generation += 1
    return _cache


def _is_twin_glyph(ch: str) -> bool:
    # Identity surfaces only, same set as core.llm: combining Mn/Me
    # (incl. overlays and variation selectors) twin a credential;
    # honest API keys never carry them.
    return ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS \
        or unicodedata.category(ch) in {"Mn", "Me"} \
        or "\ufe00" <= ch <= "\ufe0f" \
        or "\U000e0100" <= ch <= "\U000e01ef"


def _client_identity(api_key: str, base_url: str, organization: str,
                     project: str) -> str:
    # Length-prefixed fields, as in core.llm: a bare separator join
    # collides across field boundaries, attesting a different identity
    # as the cached client.
    digest = hashlib.sha256()
    for field in (api_key, base_url, organization, project):
        encoded = field.encode("utf-8", "surrogatepass")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def get_async_client() -> Optional[AsyncOpenAI]:
    """OpenAI async client for the CURRENT OPENAI_* identity.

    Env is re-read on every call (load_dotenv ran at import, so a .env
    key is in env; the lru-cached config is not consulted, it cannot
    see rotation). Only the identity digest is stored. A changed
    identity rebuilds; a revoked/invalid/dirty identity drops the
    cached client and returns None; a failed rebuild raises and never
    re-attests the stale client (its identity was never blessed).
    """
    global _aclient, _aclient_identity
    api_key = os.getenv("OPENAI_API_KEY") or ""
    # The SDK also reads these from env when not passed; they are part
    # of the client identity (endpoint/scope texts are sent to), so
    # read and pass them explicitly instead of letting them drift
    # unseen, exactly as core.llm does.
    base_url = os.getenv("OPENAI_BASE_URL") or ""
    organization = os.getenv("OPENAI_ORG_ID") or ""
    project = os.getenv("OPENAI_PROJECT_ID") or ""
    # An invisible-only key counted as present and crashed inside the
    # SDK; an invisible suffix silently minted a different credential.
    # Whitespace anywhere (leading/trailing/internal, NBSP/Zs
    # included) is refused, never strip()ed into a different
    # credential than the one configured (mirrors core.llm).
    if not api_key or len(api_key) > 512 \
            or not any(
                (unicodedata.category(ch)[0] in "LN"
                 or unicodedata.category(ch) == "So")
                and not _is_twin_glyph(ch) for ch in api_key) \
            or any(
        _is_twin_glyph(ch) or ch.isspace()
        or unicodedata.category(ch) in {"Cc", "Cf", "Co", "Cn", "Cs", "Zs"}
        for ch in api_key
    ) or any(
        len(field) > 2048 or any(
            ch.isspace() or unicodedata.category(ch) in {"Cc", "Cf", "Cs"}
            for ch in field)
        for field in (base_url, organization, project)
    ):
        # A revoked/removed/dirtied identity drops the cached client
        # too: returning it would resurrect the old credential as
        # configured.
        _aclient = None
        _aclient_identity = None
        _safe_log("warning", "OPENAI_API_KEY not set, embeddings will fail.")
        return None
    identity = _client_identity(api_key, base_url, organization, project)
    if _aclient is not None and _aclient_identity == identity:
        return _aclient
    kwargs: dict = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    if organization:
        kwargs["organization"] = organization
    if project:
        kwargs["project"] = project
    if _aclient is not None:
        _safe_log("warning", 
            "OPENAI_* identity changed; rebuilding embeddings client "
            "(previous credential/endpoint no longer attested).")
    _aclient = AsyncOpenAI(**kwargs)
    _aclient_identity = identity
    return _aclient


_inflight: Dict[str, "asyncio.Task[Optional[List[float]]]"] = {}

# Keyed by the loop object itself (weakly), like graphiti_client's
# write semaphore: a closed loop's id can be reused by a new loop.
_provider_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)


def _provider_semaphore() -> asyncio.Semaphore:
    """One fan-out bound shared by single and batch provider calls."""
    loop = asyncio.get_running_loop()
    semaphore = _provider_semaphores.get(loop)
    if semaphore is None:
        semaphore = asyncio.Semaphore(_PROVIDER_CONCURRENCY)
        _provider_semaphores[loop] = semaphore
    return semaphore


def _fetch_failed(texts, model, start_time, exc):
    """None per text; type + real HTTP status only in the log.

    The status surface is provider-controlled sync code: a hostile
    status_code/response property raising KeyboardInterrupt/SystemExit
    escaped the old except-Exception arm verbatim with its secret
    (2026-12-17 probe), so every read here is BaseException-guarded
    and the log line itself can never mask the None result.
    """
    took_ms = int((time.time() - start_time) * 1000)
    try:
        raw_status = getattr(exc, 'status_code', None)
        if raw_status is None:
            raw_status = getattr(
                getattr(exc, 'response', None), 'status_code', None)
    except BaseException:  # noqa: BLE001 - sync provider surface
        raw_status = None
    # Only a real HTTP status reaches the log; a forged string
    # status (newlines included) used to forge log records.
    status_code = raw_status if type(raw_status) is int \
        and 100 <= raw_status <= 599 else "unknown"
    # No raw exception text: str(e) is unbounded and can carry
    # newlines/secrets; type + real status is enough to act on.
    try:
        _safe_log("error", 
            f"[embed] failed model={model} batch={len(texts)} "
            f"took={took_ms}ms status={status_code} "
            f"error={safe_type_name(exc)}"
        )
    except BaseException:  # noqa: BLE001 - log never masks result
        pass
    return [None] * len(texts)


async def _fetch_embeddings(
    texts: List[str], model: str
) -> List[Optional[List[float]]]:
    """One provider call for many texts; None per text on failure.

    The embeddings API accepts a list input, so N cache misses cost one
    round-trip instead of N sequential ones.
    """
    client = get_async_client()
    try:
        available = bool(client)
    except BaseException:  # noqa: BLE001 - sync surface, no await point
        available = False
    if not available:
        return [None] * len(texts)
    start_time = time.time()
    # bounded_await only converts BaseException raised *inside* the
    # awaitable (2026-12-17 probe, mirror of core.llm): evaluating
    # client.embeddings.create(...) synchronously -- a hostile
    # embeddings property or a sync raise -- escaped verbatim with
    # its secret, and a sync CancelledError masqueraded as outer
    # cancellation. No await point runs during the sync evaluation,
    # so it is never genuine outer cancellation: None per text.
    try:
        awaitable = client.embeddings.create(input=texts, model=model)
    except BaseException as exc:  # noqa: BLE001 - sync surface
        return _fetch_failed(texts, model, start_time, exc)
    try:
        # bounded_await, not wait_for(shield(...)) (2026-12-16 probe):
        # the shield already discarded a cancel-swallowing provider's
        # late reply, but a self-cancelling provider escaped as if
        # the *caller* had been cancelled (killing the pipeline
        # instead of yielding None vectors), and a Future subclass
        # with a forged result attested vectors that never arrived.
        # bounded_await refuses the subclass, converts self-cancel /
        # provider TimeoutError to a provider failure (None below),
        # and only a real budget expiry is TimeoutError. Outer
        # cancellation still propagates, never becomes a None vector.
        resp = await bounded_await(awaitable, PROVIDER_TIMEOUT_SECONDS)
        # Provider order is documented, but honour explicit indexes.
        ordered: List[Optional[List[float]]] = [None] * len(texts)
        seen_idx = set()
        # Exact list/tuple: a foreign iterator could invent/shift vectors.
        # The response surface is sync provider code too: a hostile
        # data/index/embedding property raising BaseException leaked
        # verbatim past the old except-Exception arm (2026-12-17 probe).
        try:
            raw_data = getattr(resp, "data", None)
        except BaseException as exc:  # noqa: BLE001 - sync surface
            return _fetch_failed(texts, model, start_time, exc)
        data = raw_data if type(raw_data) in (list, tuple) else []
        for pos, item in enumerate(islice(data, len(texts))):
            try:
                idx = getattr(item, "index", pos)
            except BaseException:  # noqa: BLE001 - hostile item, skip it
                continue
            if type(idx) is not int \
                    or not 0 <= idx < len(texts) or idx in seen_idx:
                continue  # duplicate/garbage index never overwrites
            seen_idx.add(idx)
            try:
                # A provider NaN/bool/text vector is a failure (None),
                # never a cacheable hit.
                ordered[idx] = _validate_vector(item.embedding)
            except BaseException:  # noqa: BLE001 - hostile item -> None
                ordered[idx] = None
        ordered = _majority_dim_filter(ordered)
        took_ms = int((time.time() - start_time) * 1000)
        try:
            _safe_log("info", 
                f"[embed] success model={model} batch={len(texts)} "
                f"took={took_ms}ms")
        except BaseException:  # noqa: BLE001 - log never masks result
            pass
        return ordered
    except asyncio.CancelledError:
        raise  # genuine outer cancellation; bounded_await converts the rest
    except Exception as e:
        return _fetch_failed(texts, model, start_time, e)


def _normalise(text: str) -> str:
    if not _real_isinstance(text, str):
        # A __class__=str spoof was refused with ValueError via
        # _plain_str before real-type classification; keep that
        # refusal type. The claim is read guarded: a hostile
        # __class__ raising BaseException is just a non-string.
        try:
            claimed = text.__class__
        except BaseException:
            claimed = None
        # isinstance(claimed, type) would consult the claim object's own
        # __class__, which can raise BaseException+secret (2026-12-17
        # probe HOLES=4/9); classify the claim by real type too.
        if _real_isinstance(claimed, type) and issubclass(claimed, str):
            raise ValueError("text exceeds the embedding length ceiling")
        raise TypeError("text must be a string")
    # Stored content, capped on real length: a subclass lying __len__=1
    # smuggled 200k chars past the ceiling to the provider.
    try:
        text = _plain_str(text, MAX_EMBEDDING_TEXT_CHARS, "text")
    except ValueError:
        raise ValueError("text exceeds the embedding length ceiling")
    # Lone surrogates would crash the cache key's UTF-8 encode; replace
    # them once, consistently for the cache key and the provider call.
    text = text.encode("utf-8", "replace").decode("utf-8")
    text = text.replace("\n", " ").strip()
    # Invisible-only text (blank glyphs, private-use, noncharacters,
    # combining marks alone) survived strip() as non-empty: it was
    # keyed, sent to the provider and cached as a vector of
    # phantom content. It is empty for embedding purposes, exactly
    # like whitespace; punctuation/emoji/Cyrillic stay visible content.
    if not any(
        ch not in _BLANK_GLYPHS
        and unicodedata.category(ch)[0] in "LNSP"
        and unicodedata.category(ch) not in ("Co", "Cn")
        for ch in text
    ):
        return ""
    return text


def _validate_model(model) -> str:
    if model is None:
        model = get_config().llm.embedding_model
    # Stored content: strip() on a subclass attested a clean model over
    # different stored text; config-supplied names get the same check.
    try:
        plain = _plain_str(model, MAX_MODEL_CHARS, "model").strip()
    except ValueError:
        raise ValueError("model must be a bounded inert string")
    # "|" is the cache-key separator: a model carrying one collapsed
    # its dimension partition onto the suffix after the last pipe.
    if not plain or "|" in plain or not _inert(plain):
        raise ValueError("model must be a bounded inert string")
    return plain


def _cache_key(text: str, model: str) -> str:
    """Exact cache identity for one normalised provider input.

    The key used to be fingerprint(text): casefold + ё->е + NFKC +
    whitespace collapse, while the provider receives case/ё/compat
    forms verbatim. Distinct texts ("US"/"us", "все"/"всё",
    "E=mc²"/"E=mc2") shared one key, inflight task and batch slot, so
    the second silently inherited the first text's vector,
    order-dependently (probed 2026-12-16). Hash the exact normalised
    text instead; only canonical equivalence (NFC/NFD, the same text
    in Unicode) still shares. The emb2- prefix orphans pre-fix entries
    instead of serving possibly merged vectors; they age out by
    LRU/TTL. fingerprint() itself is untouched: episode dedupe wants
    the coarse fold.
    """
    digest = hashlib.sha256(
        unicodedata.normalize("NFC", text).encode("utf-8")).hexdigest()
    return f"emb2-{digest}|{model}"


async def get_embedding(
    text: str,
    model: Optional[str] = None
) -> Optional[List[float]]:
    """Embedding for one text, cache-first.

    A cached vector stays usable when no API key/client is configured;
    the client is only needed on a cache miss. Concurrent misses for the
    same text share one provider call.
    """
    model = _validate_model(model)
    text = _normalise(text)
    if not text:
        return None
    cache = _get_cache()
    cache_key = _cache_key(text, model)
    cached = await cache.get(cache_key)
    if cached is not None:
        return cached

    task = _inflight.get(cache_key)
    if task is None:
        async def _miss() -> Optional[List[float]]:
            # Re-check: another path may have filled the cache meanwhile.
            hit = await cache.get(cache_key)
            if hit is not None:
                return hit
            async with _provider_semaphore():
                (embedding,) = await _fetch_embeddings([text], model)
            if embedding is not None:
                await cache.set(cache_key, embedding, authoritative=True)
            return embedding

        task = asyncio.ensure_future(_miss())
        _inflight[cache_key] = task
        task.add_done_callback(
            lambda t, k=cache_key: _inflight.pop(k, None)
            if _inflight.get(k) is t else None)
    # Shield is intentional here, not a budget: the inflight task is
    # shared, so one caller's cancellation must not kill the fetch
    # for the other waiters (the provider call inside is already
    # bounded by PROVIDER_TIMEOUT_SECONDS). A cancelled caller
    # attests nothing; the shared result is only handed to callers
    # still waiting. But a shared task that cancels *itself* must
    # not masquerade as this caller being cancelled.
    try:
        result = await asyncio.shield(task)
    except asyncio.CancelledError:
        if not task.cancelled():
            note_outer_cancellation()
        current = asyncio.current_task()
        if current is not None and cancel_requests(current) > 0:
            raise
        raise RuntimeError("embedding fetch cancelled") from None
    return list(result) if result is not None else None


async def get_embedding_batch(
    texts: List[str],
    model: Optional[str] = None
) -> List[Optional[List[float]]]:
    """Embeddings for many texts, order preserved.

    Duplicates and cache hits cost nothing; the remaining unique misses
    go to the provider as list-input calls (chunked), not one sequential
    round-trip per text.
    """
    model = _validate_model(model)
    if type(texts) not in (list, tuple):
        # A bare string used to embed one character at a time; a list
        # subclass __iter__ invented rows over empty storage.
        raise TypeError("texts must be a list of strings")
    if len(texts) > MAX_EMBEDDING_BATCH:
        raise ValueError("embedding batch exceeds the size ceiling")
    cache = _get_cache()
    results: List[Optional[List[float]]] = [None] * len(texts)
    pending: Dict[str, tuple] = {}  # cache_key -> (text, [positions])
    for pos, raw in enumerate(texts):
        text = _normalise(raw)
        if not text:
            continue
        key = _cache_key(text, model)
        if key in pending:
            pending[key][1].append(pos)
        else:
            pending[key] = (text, [pos])

    misses = []
    for key, (text, positions) in pending.items():
        cached = await cache.get(key)
        if cached is not None:
            for pos in positions:
                results[pos] = list(cached)
        else:
            misses.append((key, text, positions))

    # Chunk by count AND payload chars: 128 x ~100k-char texts were
    # one ~12.8M-char provider call. A single text (<=100k) always
    # fits its own chunk.
    chunks = []
    chunk, chunk_chars = [], 0
    for miss in misses:
        text_chars = len(miss[1])
        if chunk and (len(chunk) >= 128
                      or chunk_chars + text_chars > MAX_BATCH_CHUNK_CHARS):
            chunks.append(chunk)
            chunk, chunk_chars = [], 0
        chunk.append(miss)
        chunk_chars += text_chars
    if chunk:
        chunks.append(chunk)
    # Bounded fan-out, shared with the single path: an unbounded
    # gather turned 5,000 misses into 40 simultaneous provider calls
    # (rate-limit hammering), and parallel batches multiplied it.
    semaphore = _provider_semaphore()

    async def _bounded(chunk):
        async with semaphore:
            return await _fetch_embeddings(
                [text for _, text, _ in chunk], model)

    fetched = await asyncio.gather(*(
        _bounded(chunk) for chunk in chunks
    )) if chunks else []
    # Consistency across chunks too (a glitch in one chunk must not
    # poison the cache beside honest vectors from another).
    flat = _majority_dim_filter(
        [v for vectors in fetched for v in vectors])
    fetched, offset = [], 0
    for chunk in chunks:
        fetched.append(flat[offset:offset + len(chunk)])
        offset += len(chunk)
    for chunk, vectors in zip(chunks, fetched):
        for (key, _text, positions), vector in zip(chunk, vectors):
            if vector is None:
                continue
            await cache.set(key, vector, authoritative=True)
            for pos in positions:
                results[pos] = list(vector)
    return _majority_dim_filter(results)


def get_cache_stats() -> Dict:
    """Get embedding cache statistics."""
    cache = _get_cache()
    return cache.stats()


async def cleanup_cache() -> int:
    """
    Cleanup expired cache entries.
    
    Returns:
        Number of entries removed
    """
    cache = _get_cache()
    return await cache.cleanup_expired()


async def save_cache():
    """Force save cache to disk."""
    cache = _get_cache()
    await cache.save()
