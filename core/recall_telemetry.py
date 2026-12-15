"""Operational recall telemetry kept separate from memory authority.

Telemetry records usage of retrieved object UUIDs and hashed query identity.
It never changes Graphiti facts, confidence, validity, or provenance.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import re
import unicodedata
import weakref
from typing import Iterable

from core.text_utils import is_mixed_script_identifier

_MAX_ID_CHARS = 200
_MAX_QUERY_CHARS = 200_000
_MAX_OBJECT_UUIDS = 1_000
_MAX_COUNT = 10**12


def _plain_str(value: str) -> str:
    # A str subclass can override strip()/__iter__ and forge identity:
    # EvilStr("mallory").strip() == "owner" minted the owner's partition.
    # Rebuild a plain str from the real stored characters.
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


def _clean_id(value, field: str) -> str:
    # Telemetry keys are identity: a bidi/zero-width look-alike user or
    # object must not mint a parallel telemetry partition, and a coerced
    # 123/None/True must not become somebody's recorded usage.
    if not isinstance(value, str):
        raise ValueError(f"{field} is required for recall telemetry")
    # Bound the raw shell before strip(): a 5M-space wrapper around "x"
    # was scanned whole and accepted as a 1-char id. Small padding stays
    # legal (documented strip contract), a huge shell does not.
    if len(value) > _MAX_ID_CHARS + 64:
        raise ValueError(f"{field} is required for recall telemetry")
    cleaned = _plain_str(value).strip()
    if not cleaned or len(cleaned) > _MAX_ID_CHARS:
        raise ValueError(f"{field} is required for recall telemetry")
    if any(
        ch.isspace() or unicodedata.category(ch)[0] in "CZ"
        for ch in cleaned
    ):
        raise ValueError(f"{field} must not contain whitespace or control characters")
    if is_mixed_script_identifier(cleaned):
        raise ValueError(f"{field} must not mix Cyrillic and Latin letters")
    return cleaned


def _record_get(record, key: str):
    # Live Neo4j records are mapping-like, not dicts; garbage records
    # attest nothing instead of crashing the reader.
    getter = getattr(record, "get", None)
    if callable(getter):
        try:
            return getter(key)
        except Exception:
            return None
    try:
        return record[key]
    except Exception:
        return None


def _clean_count(value) -> int:
    # Non-authoritative signals: garbage attests nothing (0), it never
    # crashes the reader and never invents a count. Exact int only: an
    # int subclass with lying __le__/__repr__ attested 10**30 as a count
    # and poisoned downstream repr/json.
    if type(value) is not int:
        return 0
    return value if 0 <= value <= _MAX_COUNT else 0


def _bounded_records(result) -> list:
    # A None/hostile result attests nothing instead of crashing with a
    # leaked AttributeError; at most 2 rows are read (1 expected, a 2nd
    # proves duplicate identity), so an endless records stream is bounded.
    try:
        records = result.records
    except Exception:
        return []
    rows = []
    try:
        for row in records:
            rows.append(row)
            if len(rows) >= 2:
                break
    except Exception:
        return rows
    return rows


_SURROGATES = re.compile("[\ud800-\udfff]")
_FORMAT_CHARS = re.compile(
    "[\u00ad\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f\ufeff]"
)


def query_fingerprint(query: str) -> str:
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    if len(query) > _MAX_QUERY_CHARS:
        raise ValueError("query is too large to fingerprint")
    # Lone surrogates cannot be UTF-8 encoded; replace like text_utils
    # instead of crashing the receipt/telemetry path. Canonicalise so
    # the same query typed differently is one identity, not parallel
    # partitions: NFKC (fullwidth/NFD twins), format chars removed
    # (ZWSP/bidi inside a word), casefold (STRASSE == straße). Punctu-
    # ation stays significant: this hash also binds context receipts.
    safe = _SURROGATES.sub("\ufffd", _plain_str(query))
    safe = _FORMAT_CHARS.sub("", unicodedata.normalize("NFKC", safe))
    normalized = " ".join(safe.casefold().split())
    if not normalized:
        raise ValueError("query is empty")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


# Constraints are schema, not per-recall work: creating them on every
# record_recall cost 2 of its 3 graph round trips, and concurrent first
# recalls raced duplicate DDL. Ensure once per driver instead; concurrent
# callers share the in-flight task, a failure is not cached (next call
# retries), and force=True re-runs after an external schema reset.
_constraint_tasks: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_constraint_tasks_by_id: dict = {}


async def _create_recall_constraints(driver) -> None:
    await driver.execute_query(
        """
        CREATE CONSTRAINT recall_telemetry_unique IF NOT EXISTS
        FOR (r:RecallTelemetry)
        REQUIRE (r.user_id, r.object_uuid) IS UNIQUE
        """
    )
    await driver.execute_query(
        """
        CREATE CONSTRAINT recall_query_unique IF NOT EXISTS
        FOR (q:RecallQuery)
        REQUIRE (q.user_id, q.query_hash) IS UNIQUE
        """
    )


def _cached_constraint_task(driver):
    try:
        return _constraint_tasks.get(driver), True
    except TypeError:  # driver not weak-referenceable
        entry = _constraint_tasks_by_id.get(id(driver))
        return (entry[1] if entry and entry[0] is driver else None), False


def _store_constraint_task(driver, task, weak: bool) -> None:
    if weak:
        _constraint_tasks[driver] = task
    else:
        # Strong refs: prune finished entries so non-weakref drivers
        # cannot accumulate unboundedly over a long process life.
        if len(_constraint_tasks_by_id) >= 128:
            for key in [k for k, (_, t) in _constraint_tasks_by_id.items()
                        if t.done()]:
                del _constraint_tasks_by_id[key]
        _constraint_tasks_by_id[id(driver)] = (driver, task)


def _drop_constraint_task(driver, task, weak: bool) -> None:
    try:
        if weak:
            if _constraint_tasks.get(driver) is task:
                del _constraint_tasks[driver]
        else:
            entry = _constraint_tasks_by_id.get(id(driver))
            if entry and entry[1] is task:
                del _constraint_tasks_by_id[id(driver)]
    except TypeError:
        pass


async def ensure_recall_constraints(graphiti, *, force: bool = False) -> None:
    driver = graphiti.driver
    task, weak = _cached_constraint_task(driver)
    loop = asyncio.get_running_loop()
    if task is not None and (task.get_loop() is not loop or task.cancelled()):
        _drop_constraint_task(driver, task, weak)
        task = None
    if task is None or force:
        if task is not None and not task.done():
            await asyncio.shield(task)  # never race an in-flight DDL
        task = asyncio.ensure_future(_create_recall_constraints(driver))
        _store_constraint_task(driver, task, weak)
    try:
        await asyncio.shield(task)
    except BaseException:
        if task.done() and not task.cancelled() and task.exception() is not None:
            _drop_constraint_task(driver, task, weak)  # failure retries next call
        raise


async def record_recall(graphiti, *, user_id: str, query: str, object_uuids: Iterable[str]) -> dict:
    """Record bounded usage metadata for retrieved objects.

    Query text is not persisted; only SHA-256 fingerprint is stored.
    """
    user_id = _clean_id(user_id, "user_id")
    if object_uuids is None or isinstance(object_uuids, (str, bytes, dict)):
        # A bare string used to record one telemetry row per character;
        # a dict recorded its keys. Neither is a list of retrieved ids.
        raise ValueError("object_uuids must be an iterable of ids")
    seen: set[str] = set()
    scanned = 0
    try:
        iterator = iter(object_uuids)
    except Exception:
        raise ValueError("object_uuids must be an iterable of ids") from None
    while True:
        try:
            value = next(iterator)
        except StopIteration:
            break
        except Exception:
            # A dying generator attests nothing and leaks no message.
            raise ValueError("object_uuids could not be read") from None
        scanned += 1
        if scanned > _MAX_OBJECT_UUIDS:
            raise ValueError("too many object_uuids for one recall")
        if isinstance(value, str) and len(value) <= _MAX_ID_CHARS + 64 \
                and not _plain_str(value).strip():
            continue  # blank slots attest nothing, as before
        seen.add(_clean_id(value, "object_uuid"))
    uuids = sorted(seen)
    if not uuids:
        return {"recorded": 0, "query_hash": None, "authoritative": False}
    qhash = query_fingerprint(query)
    await ensure_recall_constraints(graphiti)
    result = await graphiti.driver.execute_query(
        """
        MERGE (q:RecallQuery {user_id:$user_id, query_hash:$query_hash})
        ON CREATE SET q.first_seen_at=datetime(), q.count=0
        SET q.count=q.count+1, q.last_seen_at=datetime()
        WITH q
        UNWIND $object_uuids AS object_uuid
        MERGE (r:RecallTelemetry {user_id:$user_id, object_uuid:object_uuid})
        ON CREATE SET r.recall_count=0, r.first_recalled_at=datetime()
        SET r.recall_count=r.recall_count+1, r.last_recalled_at=datetime()
        MERGE (r)-[seen:SEEN_IN_QUERY]->(q)
        ON CREATE SET seen.first_seen_at=datetime(), seen.count=0
        SET seen.count=seen.count+1, seen.last_seen_at=datetime()
        RETURN count(r) AS recorded
        """,
        user_id=user_id,
        query_hash=qhash,
        object_uuids=uuids,
    )
    rows = _bounded_records(result)
    # Duplicate result rows: neither copy speaks for the write.
    raw_recorded = _record_get(rows[0], "recorded") if len(rows) == 1 else 0
    recorded = _clean_count(raw_recorded)
    if recorded > len(uuids):
        recorded = 0  # the write cannot attest more rows than it sent
    return {"recorded": recorded, "query_hash": qhash, "authoritative": False}


async def read_recall_signals(graphiti, *, user_id: str, object_uuid: str) -> dict:
    user_id = _clean_id(user_id, "user_id")
    object_uuid = _clean_id(object_uuid, "object_uuid")
    result = await graphiti.driver.execute_query(
        """
        MATCH (r:RecallTelemetry {user_id:$user_id, object_uuid:$object_uuid})
        OPTIONAL MATCH (r)-[:SEEN_IN_QUERY]->(q:RecallQuery {user_id:$user_id})
        RETURN coalesce(r.recall_count,0) AS recall_count,
               count(DISTINCT q.query_hash) AS unique_queries,
               r.first_recalled_at AS first_recalled_at,
               r.last_recalled_at AS last_recalled_at
        """,
        user_id=user_id,
        object_uuid=object_uuid,
    )
    rows = _bounded_records(result)
    if len(rows) != 1:
        # No row: nothing recorded. Duplicate rows (unique constraint
        # broken/absent): neither copy speaks, picking rows[0] silently
        # understated usage.
        return {
            "recall_count": 0,
            "unique_queries": 0,
            "first_recalled_at": None,
            "last_recalled_at": None,
            "authoritative": False,
        }
    record = rows[0]

    def _stamp(value):
        # Only inert stamps pass: a bounded plain string without
        # control/format/separator chars, or a real date/datetime.
        # Hostile objects and newline/bidi strings attested verbatim
        # before and poisoned logs/json downstream.
        if isinstance(value, (datetime.datetime, datetime.date)):
            return value
        if type(value) is str and len(value) <= 64 and not any(
            unicodedata.category(ch)[0] in "CZ" for ch in value
        ):
            return value
        return None

    recall_count = _clean_count(_record_get(record, "recall_count"))
    # Unique queries cannot exceed total recalls; an impossible pair
    # (2 recalls, 999 unique) attests only the consistent bound.
    unique_queries = min(
        _clean_count(_record_get(record, "unique_queries")), recall_count
    )
    return {
        "recall_count": recall_count,
        "unique_queries": unique_queries,
        "first_recalled_at": _stamp(_record_get(record, "first_recalled_at")),
        "last_recalled_at": _stamp(_record_get(record, "last_recalled_at")),
        "authoritative": False,
    }
