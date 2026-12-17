"""Embedding cache clear/cleanup cancellation must not resurrect rows.

Probe 2026-12-16: clear() emptied memory, then queued its save behind
an in-flight save; cancelling the caller there left the old snapshot
on disk, so cleared rows came back after restart. The removal save
now runs shielded/tracked: caller cancellation propagates at once,
the queued save still writes the post-removal snapshot.
"""
import asyncio
import json
import time
from datetime import datetime, timedelta, timezone

import pytest

from core.embeddings import CacheEntry, EmbeddingCache


def _slow_write(cache, delay=0.3):
    orig = cache._write_snapshot

    def slow(data):
        time.sleep(delay)
        orig(data)

    cache._write_snapshot = slow


@pytest.mark.asyncio
async def test_cancelled_clear_does_not_resurrect_after_restart(tmp_path):
    path = tmp_path / "c.json"
    cache = EmbeddingCache(max_size=10, ttl_hours=24, cache_file=path)
    await cache.set("abc|model", [1.0, 0.0])
    _slow_write(cache)
    save_task = asyncio.create_task(cache.save())
    await asyncio.sleep(0.05)  # in-flight save holds the save lock
    clear_task = asyncio.create_task(cache.clear())
    await asyncio.sleep(0.05)  # memory cleared, save queued
    clear_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await clear_task
    await save_task
    await asyncio.sleep(0.6)  # shielded removal save lands after
    assert json.loads(path.read_text()) == {}
    restarted = EmbeddingCache(max_size=10, ttl_hours=24, cache_file=path)
    assert await restarted.get("abc|model") is None


@pytest.mark.asyncio
async def test_clear_still_persists_without_cancellation(tmp_path):
    path = tmp_path / "c.json"
    cache = EmbeddingCache(max_size=10, ttl_hours=24, cache_file=path)
    await cache.set("abc|model", [1.0, 0.0])
    await cache.save()
    await cache.clear()
    assert json.loads(path.read_text()) == {}
    assert await cache.get("abc|model") is None


@pytest.mark.asyncio
async def test_cancelled_cleanup_expired_still_persists_removal(tmp_path):
    path = tmp_path / "c.json"
    cache = EmbeddingCache(max_size=10, ttl_hours=1, cache_file=path)
    await cache.set("old|model", [1.0, 0.0])
    await cache.set("new|model", [0.0, 1.0])
    cache._cache["old|model"] = CacheEntry(
        embedding=[1.0, 0.0],
        created_at=datetime.now(timezone.utc) - timedelta(hours=2))
    cache._dirty = True
    _slow_write(cache)
    save_task = asyncio.create_task(cache.save())
    await asyncio.sleep(0.05)
    cleanup_task = asyncio.create_task(cache.cleanup_expired())
    await asyncio.sleep(0.05)
    cleanup_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cleanup_task
    await save_task
    await asyncio.sleep(0.6)
    assert set(json.loads(path.read_text())) == {"new|model"}
