#!/usr/bin/env python3
"""Namespace-safe Episodic deduplication utility.

Duplicates are equal only inside the same group_id and after text normalization.
Dry-run is the default. Mutation requires --apply; physical purge is a separate,
explicit option.
"""

import argparse
import asyncio
import hashlib
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from core.graphiti_client import get_graphiti_client


# Single fingerprint authority: core.text_utils (ё/NFKC/format-char aware).
# A second local copy here silently diverged from ingest dedupe.
from core.text_utils import fingerprint, normalize_text as normalize  # noqa: E402,F401


async def fetch_episodes(driver) -> list[dict]:
    result = await driver.execute_query(
        """
        MATCH (e:Episodic)
        WHERE coalesce(e.deleted, false) = false
        RETURN e.uuid AS uuid,
               coalesce(e.content, e.episode_body, '') AS text,
               coalesce(e.group_id, 'unknown') AS group_id,
               e.created_at AS created_at,
               e.reference_time AS reference_time
        """
    )
    episodes = []
    for record in getattr(result, "records", None) or []:
        try:
            episodes.append({
                "uuid": record["uuid"],
                "text": record["text"] or "",
                "group_id": record["group_id"],
                "created_at": record["created_at"],
                "reference_time": record["reference_time"],
            })
        except (KeyError, TypeError, IndexError):
            continue  # one malformed record must not kill the whole scan
    return episodes


def duplicate_groups(episodes) -> list[list[dict]]:
    """Namespace-scoped duplicate groups from raw episode rows.

    Empty bodies, missing uuids and the synthetic 'unknown' group are
    not duplicates of each other; the same uuid listed twice is one
    episode. Pure and read-only so it can be tested without Neo4j.
    """
    groups: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    if isinstance(episodes, (str, bytes, dict)) or episodes is None:
        return []
    for episode in episodes:
        if not isinstance(episode, dict):
            continue
        uid = episode.get("uuid")
        group = episode.get("group_id")
        text = episode.get("text")
        if not isinstance(uid, str) or not uid.strip():
            continue
        if not isinstance(group, str) or not group.strip() \
                or group.strip().casefold() == "unknown":
            continue
        if not isinstance(text, str) or not text.strip():
            continue
        row = dict(episode, fp=fingerprint(text))
        groups[(group.strip(), row["fp"])].setdefault(uid.strip(), row)
    return [list(by_uuid.values()) for by_uuid in groups.values()
            if len(by_uuid) > 1]


async def set_fingerprint(driver, uuid: str, fp: str) -> None:
    await driver.execute_query(
        "MATCH (e:Episodic {uuid:$uuid}) SET e.fingerprint=$fp",
        uuid=uuid,
        fp=fp,
    )


async def mark_duplicate(driver, uuid: str, master_uuid: str) -> None:
    await driver.execute_query(
        """
        MATCH (e:Episodic {uuid:$uuid})
        SET e.deleted=true, e.duplicate_of=$master, e.deleted_at=$deleted_at
        """,
        uuid=uuid,
        master=master_uuid,
        deleted_at=datetime.now(timezone.utc).isoformat(),
    )


async def purge_deleted(driver, days: int) -> int:
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError("days must be an integer >= 1")
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    result = await driver.execute_query(
        """
        MATCH (e:Episodic)
        WHERE e.deleted = true
          AND e.deleted_at IS NOT NULL
          AND datetime(e.deleted_at) < datetime($cutoff)
        DETACH DELETE e
        RETURN count(*) AS purged
        """,
        cutoff=cutoff.isoformat(),
    )
    return result.records[0]["purged"] if result.records else 0


def _master_sort_key(item: dict):
    timestamp = item.get("reference_time") or item.get("created_at")
    return (str(timestamp or ""), item["uuid"])


async def main(*, dry_run: bool = True, purge_days: int | None = None):
    graphiti = await get_graphiti_client().ensure_ready()
    driver = graphiti.driver
    episodes = await fetch_episodes(driver)

    dup_groups = duplicate_groups(episodes)
    duplicates = sum(len(items) - 1 for items in dup_groups)
    print(f"Episodes scanned: {len(episodes)}")
    print(f"Namespace-scoped duplicate candidates: {duplicates}")

    if dry_run:
        print("✅ Dry run complete; no mutations applied. Re-run with --apply to mutate.")
        return

    # Deduplication with mutations is disabled until provenance-preserving
    # canonical identity and Graphiti-backed regression tests are available.
    raise RuntimeError("episode deduplication apply is disabled pending safety review")

    fingerprints_set = 0
    duplicates_marked = 0
    for items in dup_groups:
        for episode in items:
            await set_fingerprint(driver, episode["uuid"], episode["fp"])
            fingerprints_set += 1

        if len(items) <= 1:
            continue
        ordered = sorted(items, key=_master_sort_key)
        master_uuid = ordered[0]["uuid"]
        for duplicate in ordered[1:]:
            await mark_duplicate(driver, duplicate["uuid"], master_uuid)
            duplicates_marked += 1

    print(f"Fingerprints set: {fingerprints_set}")
    print(f"Duplicates soft-deleted: {duplicates_marked}")

    if purge_days is not None:
        if purge_days < 1:
            raise ValueError("purge_days must be >= 1")
        purged = await purge_deleted(driver, purge_days)
        print(f"Physically purged deleted episodes older than {purge_days} days: {purged}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Namespace-safe Episodic deduplication", allow_abbrev=False)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply soft-delete/fingerprint mutations. Default is dry-run.",
    )
    parser.add_argument(
        "--purge-deleted-days",
        type=int,
        default=None,
        help="With --apply, hard-delete already soft-deleted episodes older than N days",
    )
    args = parser.parse_args()
    # Validate before connecting: a purge request without --apply must
    # never be silently ignored, and apply is disabled pending safety
    # review -- fail fast instead of scanning the whole graph first.
    if args.purge_deleted_days is not None and not args.apply:
        parser.error("--purge-deleted-days requires --apply")
    if args.purge_deleted_days is not None and args.purge_deleted_days < 1:
        parser.error("--purge-deleted-days must be >= 1")
    if args.apply:
        parser.error("episode deduplication apply is disabled pending safety review")
    asyncio.run(main(dry_run=True, purge_days=None))
