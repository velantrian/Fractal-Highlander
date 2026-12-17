#!/usr/bin/env python3
"""Audit authorship links over visible episodes only.

Orphan previews are memory content: an erased/quarantined episode must
never reappear here just because it has no AUTHORED edge.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import (bounded_rows, count_text, inert, owner_id,
                          record_value, safe_attr)  # noqa: E402
from core.driver_bounds import bounded_await  # noqa: E402
from core.erasure_guard import visible_node  # noqa: E402
from core.graphiti_client import get_graphiti_client  # noqa: E402
from core.text_utils import safe_type_name, safe_stderr_print


_TIMEOUT_S = 30.0


async def _query(driver, cypher: str, cap: int, **params):
    """Bounded query: hung driver / endless forged records must not hang
    or flood the audit; truncation is said aloud."""
    # bounded_await, not wait_for (2026-12-16 probe): a driver
    # swallowing CancelledError attested forged rows / hung 7x
    # past the budget; the abandoned call is discarded.
    try:
        pending = driver.execute_query(cypher, **params)
    except BaseException:  # noqa: BLE001 - sync raise before bounded_await
        raise RuntimeError("graph query could not be started") from None
    result = await bounded_await(pending, _TIMEOUT_S)
    rows, truncated = bounded_rows(safe_attr(result, "records"), cap)
    if truncated:
        print(f"… more rows (not printed, showing first {cap})")
    return rows


async def run_audit() -> None:
    print("Connecting to Neo4j...")
    try:
        pending = get_graphiti_client().ensure_ready()
    except BaseException:  # noqa: BLE001 - sync raise before bounded_await
        raise RuntimeError("graph client could not be started") from None
    graphiti = await bounded_await(pending, _TIMEOUT_S)
    driver = safe_attr(graphiti, "driver")
    if driver is None:
        raise RuntimeError("graph driver is not available")
    owner = owner_id()

    print("\n=== 1. Existing Authorship Links (visible episodes) ===")
    rows = await _query(driver,
        "MATCH (u:User)-[:AUTHORED]->(e:Episodic) WHERE " + visible_node("e") +
        " RETURN substring(coalesce(u.user_id,''),0,201) AS user_id,"
        " substring(coalesce(e.group_id,''),0,201) AS group_id, count(*) AS cnt"
        " ORDER BY cnt DESC, user_id, group_id LIMIT 100", 100)
    if not rows:
        print("No existing AUTHORED relationships found.")
    for record in rows:
        print(f"User: {inert(record_value(record, 'user_id'))}, Group: {inert(record_value(record, 'group_id'))}, "
              f"Count: {count_text(record_value(record, 'cnt'))}")

    print("\n=== 2. Orphan Episodes (No Author) Stats (visible) ===")
    rows = await _query(driver,
        "MATCH (e:Episodic) WHERE " + visible_node("e") +
        " AND NOT EXISTS { MATCH (:User)-[:AUTHORED]->(e) }"
        " RETURN substring(coalesce(e.group_id,''),0,201) AS group_id,"
        " substring(coalesce(e.source_description,''),0,201) AS src, count(*) AS cnt"
        " ORDER BY cnt DESC, group_id, src LIMIT 100", 100)
    if not rows:
        print("No orphan episodes found.")
    for record in rows:
        print(f"Group: {inert(record_value(record, 'group_id'))}, Source: {inert(record_value(record, 'src'))}, "
              f"Count: {count_text(record_value(record, 'cnt'))}")

    print("\n=== 3. Orphan Episodes Examples (Top 10, visible) ===")
    rows = await _query(driver,
        "MATCH (e:Episodic) WHERE " + visible_node("e") +
        " AND NOT EXISTS { MATCH (:User)-[:AUTHORED]->(e) }"
        " RETURN substring(coalesce(e.uuid,''),0,201) AS uuid,"
        " substring(coalesce(e.group_id,''),0,201) AS group_id,"
        " substring(coalesce(e.source,''),0,201) AS source,"
        " substring(coalesce(e.source_description,''),0,201) AS src,"
        " substring(coalesce(e.content,''),0,121) AS preview"
        " ORDER BY uuid LIMIT 10", 10)
    for record in rows:
        print(f"UUID: {inert(record_value(record, 'uuid'))}")
        print(f"  Group: {inert(record_value(record, 'group_id'))}")
        print(f"  Source: {inert(record_value(record, 'source'))}, Desc: {inert(record_value(record, 'src'))}")
        print(f"  Preview: {inert(record_value(record, 'preview'), max_len=120)}")
        print("-" * 40)

    print("\n=== 4. Owner <-> Identity Entity Link ===")
    rows = await _query(driver,
        "MATCH (u:User {user_id:$owner})-[:IS]->(p:Entity) WHERE " + visible_node("p") +
        " RETURN substring(coalesce(p.name,''),0,201) AS name,"
        " substring(coalesce(p.group_id,''),0,201) AS group_id"
        " ORDER BY name, group_id LIMIT 5", 5,
        owner=owner)
    if rows:
        for record in rows:
            print(f"Link exists: User({inert(owner)}) -[:IS]-> "
                  f"Entity({inert(record_value(record, 'name'))}) [{inert(record_value(record, 'group_id'))}]")
    else:
        print("Link DOES NOT exist (or identity entity is not visible).")


if __name__ == "__main__":
    try:
        asyncio.run(run_audit())
    except KeyboardInterrupt:
        # main.py mirror: genuine Ctrl-C and a forged interrupt with a
        # secret-bearing message both end here, message never printed.
        safe_stderr_print("Interrupted")
        raise SystemExit(130) from None
    except SystemExit as exc:
        # Numeric/None exit is intentional; a string/object code is
        # printed by the interpreter verbatim -- a forged
        # SystemExit(secret) must not leak through the guard.
        if exc.code is None or type(exc.code) is int:
            raise
        safe_stderr_print(f"Error during audit: {safe_type_name(exc)}")
        raise SystemExit(1) from None
    except BaseException as exc:  # noqa: BLE001 - no traceback: may embed credentials
        # Exception plus any custom BaseException subclass a forged
        # driver/record raises past an except-Exception guard.
        safe_stderr_print(f"Error during audit: {safe_type_name(exc)}")
        raise SystemExit(1) from None
