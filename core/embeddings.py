"""
Embedding Service with LRU Cache and TTL

Provides cached embeddings with automatic expiration and size limits.
"""

import asyncio
import json
import logging
import math
import os
import time
import unicodedata
from itertools import islice
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from openai import AsyncOpenAI
from dotenv import load_dotenv

from core.text_utils import fingerprint
from core.config import get_config

load_dotenv()
logger = logging.getLogger(__name__)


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


def _inert(value: str) -> bool:
    """No whitespace/control/invisible chars in an identifier."""
    return not any(
        ch.isspace()
        or unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp")
        for ch in value
    )


def _validate_vector(embedding) -> List[float]:
    """A cacheable vector: non-empty list/tuple of finite real numbers.

    NaN/inf/bool/str elements used to be stored verbatim: NaN and Infinity
    were written to disk as invalid JSON and reloaded as poisoned vectors
    that every later lookup returned as a hit. Reject, never coerce text.
    """
    if not isinstance(embedding, (list, tuple)) or not embedding \
            or len(embedding) > MAX_EMBEDDING_DIM:
        raise ValueError("embedding must be a non-empty list of numbers")
    out = []
    for x in embedding:
        if isinstance(x, bool) or not isinstance(x, (int, float)) \
                or not math.isfinite(x):
            raise ValueError("embedding elements must be finite numbers")
        out.append(float(x))
    return out


def _validate_key(key) -> str:
    if not isinstance(key, str) or not key \
            or len(key) > MAX_KEY_CHARS or not _inert(key):
        raise ValueError("cache key must be a bounded inert string")
    return key


@dataclass
class CacheEntry:
    """Cache entry with creation timestamp for TTL."""
    embedding: List[float]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def is_expired(self, ttl_hours: int) -> bool:
        """Check if entry has expired (fail closed on garbage TTL/clock)."""
        if isinstance(ttl_hours, bool) \
                or not isinstance(ttl_hours, (int, float)) \
                or not math.isfinite(ttl_hours) or ttl_hours <= 0 \
                or ttl_hours > MAX_TTL_HOURS:
            return True
        if not isinstance(self.created_at, datetime):
            return True  # garbage timestamp is expired, never a crash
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
        if isinstance(max_size, bool) or not isinstance(max_size, int) \
                or not 1 <= max_size <= MAX_CACHE_SIZE:
            raise ValueError("max_size must be an integer in 1..50000")
        if isinstance(ttl_hours, bool) \
                or not isinstance(ttl_hours, (int, float)) \
                or not math.isfinite(ttl_hours) or ttl_hours <= 0 \
                or ttl_hours > MAX_TTL_HOURS:
            raise ValueError("ttl_hours must be finite in (0, 8760]")
        self.max_size = max_size
        self.ttl_hours = ttl_hours
        self.cache_file = cache_file or Path(__file__).parent.parent / ".embedding_cache.json"
        
        # OrderedDict for LRU behavior
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = asyncio.Lock()
        self._loaded = False
        self._dirty = False
        self._save_counter = 0
        self._generation = 0  # bumped on every mutation; guards dirty-clearing
        self._last_save_at = 0.0
        self._save_lock = asyncio.Lock()  # serialises whole-file writes
        
        # Stats
        self.hits = 0
        self.misses = 0
    
    async def _ensure_loaded(self):
        """Load cache from disk if not already loaded."""
        if self._loaded:
            return
        
        async with self._lock:
            if self._loaded:
                return
            
            if self.cache_file.exists() and \
                    self.cache_file.stat().st_size > MAX_CACHE_FILE_BYTES:
                # A hand-planted multi-GB file must not be json.load-ed
                # whole into RAM before any entry bound can apply.
                logger.warning("Embedding cache file too large; ignoring it")
            elif self.cache_file.exists():
                try:
                    with open(self.cache_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    # Convert to CacheEntry objects
                    now = datetime.now(timezone.utc)
                    loaded_count = 0
                    expired_count = 0
                    
                    if not isinstance(data, dict):
                        data = {}
                    for key, value in data.items():
                        # One corrupt entry must not poison the whole cache.
                        try:
                            _validate_key(key)
                            if isinstance(value, list):
                                entry = CacheEntry(
                                    embedding=_validate_vector(value))
                            elif isinstance(value, dict):
                                created_at = datetime.fromisoformat(
                                    value.get('created_at', now.isoformat()))
                                if created_at.tzinfo is None:
                                    # Legacy/hand-edited files: assume UTC
                                    # instead of crashing the whole load.
                                    created_at = created_at.replace(tzinfo=timezone.utc)
                                entry = CacheEntry(
                                    embedding=_validate_vector(
                                        value['embedding']),
                                    created_at=created_at
                                )
                            else:
                                continue
                        except Exception:
                            continue

                        # Skip expired entries
                        if entry.is_expired(self.ttl_hours):
                            expired_count += 1
                            continue
                        
                        self._cache[key] = entry
                        loaded_count += 1
                        
                        # Enforce max size during load
                        if len(self._cache) >= self.max_size:
                            break
                    
                    logger.info(
                        f"Loaded {loaded_count} embeddings from cache "
                        f"(expired: {expired_count}, max: {self.max_size})"
                    )
                except Exception as e:
                    logger.warning("Failed to load embedding cache: %s", type(e).__name__)
            
            self._loaded = True
    
    async def get(self, key: str) -> Optional[List[float]]:
        """
        Get embedding from cache.
        
        Args:
            key: Cache key (fingerprint|model)
            
        Returns:
            Embedding list or None if not found/expired
        """
        _validate_key(key)
        await self._ensure_loaded()
        
        async with self._lock:
            if key not in self._cache:
                self.misses += 1
                return None
            
            entry = self._cache[key]
            
            # Check TTL
            if entry.is_expired(self.ttl_hours):
                del self._cache[key]
                self.misses += 1
                self._dirty = True
                self._generation += 1
                return None

            # Move to end for LRU
            self._cache.move_to_end(key)
            self.hits += 1
            # Copy: callers must not mutate the cached vector in place.
            return list(entry.embedding)
    
    async def set(self, key: str, embedding: List[float]):
        """
        Store embedding in cache.
        
        Args:
            key: Cache key
            embedding: Embedding vector
        """
        _validate_key(key)
        vector = _validate_vector(embedding)
        await self._ensure_loaded()

        async with self._lock:
            # Updating an existing key must not evict an innocent entry.
            if key not in self._cache:
                while len(self._cache) >= self.max_size and self._cache:
                    self._cache.popitem(last=False)
            self._cache[key] = CacheEntry(embedding=vector)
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

    def _snapshot(self):
        """Serializable copy + generation (call under _lock)."""
        data = {
            key: {
                'embedding': list(entry.embedding),
                'created_at': entry.created_at.isoformat(),
            }
            for key, entry in self._cache.items()
        }
        return data, self._generation

    def _write_snapshot(self, data) -> None:
        # Atomic: a crash mid-write must not truncate the only cache file.
        tmp = self.cache_file.with_suffix(self.cache_file.suffix + '.tmp')
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False)
        os.replace(tmp, self.cache_file)

    async def save(self):
        """Save cache to disk (serialised in a thread, not on the loop)."""
        async with self._save_lock:
            async with self._lock:
                if not self._dirty:
                    return
                data, generation = self._snapshot()
            try:
                await asyncio.to_thread(self._write_snapshot, data)
            except Exception as e:
                logger.warning("Failed to save embedding cache: %s", type(e).__name__)
                return
            async with self._lock:
                self._last_save_at = time.monotonic()
                if self._generation == generation:
                    self._dirty = False
            logger.debug(f"Saved {len(data)} embeddings to cache")

    async def clear(self):
        """Clear all cache entries."""
        await self._ensure_loaded()
        async with self._lock:
            self._cache.clear()
            self._dirty = True
            self._generation += 1
        await self.save()
    
    async def cleanup_expired(self) -> int:
        """
        Remove expired entries.
        
        Returns:
            Number of entries removed
        """
        await self._ensure_loaded()
        async with self._lock:
            expired_keys = [
                key for key, entry in self._cache.items()
                if entry.is_expired(self.ttl_hours)
            ]
            
            for key in expired_keys:
                del self._cache[key]
            
            if expired_keys:
                self._dirty = True
                self._generation += 1

        if expired_keys:
            await self.save()
        return len(expired_keys)
    
    def stats(self) -> Dict:
        """Get cache statistics."""
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": f"{hit_rate:.1f}%",
            "ttl_hours": self.ttl_hours
        }


# Global instances
_aclient: Optional[AsyncOpenAI] = None
_cache: Optional[EmbeddingCache] = None


def _get_cache() -> EmbeddingCache:
    """Get or create cache instance."""
    global _cache
    if _cache is None:
        config = get_config()
        _cache = EmbeddingCache(
            max_size=config.cache.embedding_cache_max_size,
            ttl_hours=config.cache.embedding_cache_ttl_hours
        )
    return _cache


def get_async_client() -> Optional[AsyncOpenAI]:
    """Get or create OpenAI async client."""
    global _aclient
    if _aclient is None:
        config = get_config()
        api_key = config.llm.openai_api_key
        if not api_key:
            logger.warning("OPENAI_API_KEY not set, embeddings will fail.")
            return None
        _aclient = AsyncOpenAI(api_key=api_key)
    return _aclient


_inflight: Dict[str, "asyncio.Task[Optional[List[float]]]"] = {}


async def _fetch_embeddings(
    texts: List[str], model: str
) -> List[Optional[List[float]]]:
    """One provider call for many texts; None per text on failure.

    The embeddings API accepts a list input, so N cache misses cost one
    round-trip instead of N sequential ones.
    """
    client = get_async_client()
    if not client:
        return [None] * len(texts)
    start_time = time.time()
    try:
        resp = await client.embeddings.create(input=texts, model=model)
        # Provider order is documented, but honour explicit indexes.
        ordered: List[Optional[List[float]]] = [None] * len(texts)
        seen_idx = set()
        for pos, item in enumerate(islice(resp.data, len(texts))):
            idx = getattr(item, "index", pos)
            if isinstance(idx, bool) or not isinstance(idx, int) \
                    or not 0 <= idx < len(texts) or idx in seen_idx:
                continue  # duplicate/garbage index never overwrites
            seen_idx.add(idx)
            try:
                # A provider NaN/bool/text vector is a failure (None),
                # never a cacheable hit.
                ordered[idx] = _validate_vector(item.embedding)
            except (ValueError, AttributeError):
                ordered[idx] = None
        took_ms = int((time.time() - start_time) * 1000)
        logger.info(
            f"[embed] success model={model} batch={len(texts)} took={took_ms}ms")
        return ordered
    except Exception as e:
        took_ms = int((time.time() - start_time) * 1000)
        raw_status = getattr(e, 'status_code', None)
        if raw_status is None:
            raw_status = getattr(
                getattr(e, 'response', None), 'status_code', None)
        # Only a real HTTP status reaches the log; a forged string
        # status (newlines included) used to forge log records.
        status_code = raw_status if isinstance(raw_status, int) \
            and not isinstance(raw_status, bool) \
            and 100 <= raw_status <= 599 else "unknown"
        if status_code == "unknown":
            text_e = str(e)[:200]
            if "429" in text_e:
                status_code = "429"
            elif "402" in text_e:
                status_code = "402"
        logger.error(
            f"[embed] failed model={model} batch={len(texts)} "
            f"took={took_ms}ms status={status_code} "
            f"error={type(e).__name__}: "
            f"{''.join(ch if ch.isprintable() else '?' for ch in str(e)[:100])}"
        )
        return [None] * len(texts)


def _normalise(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if len(text) > MAX_EMBEDDING_TEXT_CHARS:
        raise ValueError("text exceeds the embedding length ceiling")
    # Lone surrogates would crash fingerprint's UTF-8 encode; replace
    # them once, consistently for the cache key and the provider call.
    text = text.encode("utf-8", "replace").decode("utf-8")
    return text.replace("\n", " ").strip()


def _validate_model(model) -> str:
    if model is None:
        return get_config().llm.embedding_model
    if not isinstance(model, str) or not model.strip() \
            or len(model) > MAX_MODEL_CHARS or not _inert(model.strip()):
        raise ValueError("model must be a bounded inert string")
    return model.strip()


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
    cache_key = f"{fingerprint(text)}|{model}"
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
            (embedding,) = await _fetch_embeddings([text], model)
            if embedding is not None:
                await cache.set(cache_key, embedding)
            return embedding

        task = asyncio.ensure_future(_miss())
        _inflight[cache_key] = task
        task.add_done_callback(
            lambda t, k=cache_key: _inflight.pop(k, None)
            if _inflight.get(k) is t else None)
    result = await asyncio.shield(task)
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
    if not isinstance(texts, (list, tuple)):
        # A bare string used to embed one character at a time.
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
        key = f"{fingerprint(text)}|{model}"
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

    chunk_size = 128
    chunks = [misses[i:i + chunk_size]
              for i in range(0, len(misses), chunk_size)]
    # Bounded fan-out: an unbounded gather turned 5,000 misses into 40
    # simultaneous provider calls (rate-limit hammering).
    semaphore = asyncio.Semaphore(_BATCH_CONCURRENCY)

    async def _bounded(chunk):
        async with semaphore:
            return await _fetch_embeddings(
                [text for _, text, _ in chunk], model)

    fetched = await asyncio.gather(*(
        _bounded(chunk) for chunk in chunks
    )) if chunks else []
    for chunk, vectors in zip(chunks, fetched):
        for (key, _text, positions), vector in zip(chunk, vectors):
            if vector is None:
                continue
            await cache.set(key, vector)
            for pos in positions:
                results[pos] = list(vector)
    return results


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
