#!/usr/bin/env python3
"""Analyze visible graph structure (erased/quarantined objects stay hidden)."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import (bounded_rows, count_text, first_label, inert,  # noqa: E402
                          record_value, safe_attr)
from core.driver_bounds import bounded_await  # noqa: E402
from core.erasure_guard import visible_edge, visible_node  # noqa: E402
from core.graphiti_client import get_graphiti_client  # noqa: E402
from core.text_utils import safe_type_name, safe_stderr_print

_TIMEOUT_S = 30.0


async def _query(driver, cypher: str, cap: int):
    """Bounded query: a hung driver must not hang diagnostics, and a
    forged endless record stream is capped with truncation said aloud."""
    # bounded_await, not wait_for (2026-12-16 probe): a driver
    # swallowing CancelledError attested forged rows / hung 7x
    # past the budget; the abandoned call is discarded.
    try:
        pending = driver.execute_query(cypher)
    except BaseException:  # noqa: BLE001 - sync raise before bounded_await
        raise RuntimeError("graph query could not be started") from None
    result = await bounded_await(pending, _TIMEOUT_S)
    rows, truncated = bounded_rows(safe_attr(result, "records"), cap)
    if truncated:
        print(f"  … more rows (not printed, showing first {cap})")
    return rows


async def analyze_graph() -> None:
    print("=== GRAPH ANALYSIS (visible objects only) ===")
    try:
        pending = get_graphiti_client().ensure_ready()
    except BaseException:  # noqa: BLE001 - sync raise before bounded_await
        raise RuntimeError("graph client could not be started") from None
    graphiti = await bounded_await(pending, _TIMEOUT_S)
    driver = safe_attr(graphiti, "driver")
    if driver is None:
        raise RuntimeError("graph driver is not available")

    print("\n1. Visible node counts by label:")
    rows = await _query(driver,
        "MATCH (n) WHERE " + visible_node("n") +
        " UNWIND labels(n) AS label RETURN label, count(*) AS count"
        " ORDER BY count DESC, label LIMIT 50", 50)
    for record in rows:
        print(f"  {inert(record_value(record, 'label'))}: {count_text(record_value(record, 'count'))}")

    print("\n2. Visible Episodic nodes by name pattern:")
    rows = await _query(driver,
        "MATCH (n:Episodic) WHERE " + visible_node("n") +
        " RETURN substring(coalesce(n.name,''),0,201) AS name, count(*) AS count"
        " ORDER BY count DESC, name LIMIT 10", 10)
    for record in rows:
        print(f"  '{inert(record_value(record, 'name'))}': {count_text(record_value(record, 'count'))}")

    print("\n3. User nodes:")
    rows = await _query(driver,
        "MATCH (u:User) WHERE " + visible_node("u") +
        " RETURN substring(coalesce(u.user_id,''),0,201) AS user_id,"
        " substring(coalesce(u.name,''),0,201) AS name"
        " ORDER BY user_id LIMIT 100", 100)
    for record in rows:
        print(f"  User ID: {inert(record_value(record, 'user_id'))}, Name: {inert(record_value(record, 'name'))}")

    print("\n4. User relationships:")
    rows = await _query(driver,
        "MATCH (u:User)-[r]->(n) WHERE " + visible_edge("r", "u", "n") +
        " RETURN substring(coalesce(u.user_id,''),0,201) AS user_id,"
        " type(r) AS rel, labels(n) AS labels,"
        " substring(coalesce(n.name,''),0,51) AS name, count(*) AS count"
        " ORDER BY count DESC, user_id, rel LIMIT 10", 10)
    for record in rows:
        # A string labels value would attest its first character as the
        # node label; only a real list/tuple of labels counts, read
        # through the base class (forged __getitem__/__bool__ attest
        # nothing, hostile __class__ never consulted).
        label = first_label(record_value(record, "labels"))
        print(f"  {inert(record_value(record, 'user_id'))} -[{inert(record_value(record, 'rel'))}]-> "
              f"{inert(label)} '{inert(record_value(record, 'name'), max_len=50)}': "
              f"{count_text(record_value(record, 'count'))}")

    print("\n5. Recent visible Episodic nodes:")
    rows = await _query(driver,
        "MATCH (n:Episodic) WHERE n.created_at IS NOT NULL AND " + visible_node("n") +
        " RETURN substring(coalesce(n.name,''),0,201) AS name,"
        " substring(coalesce(n.group_id,''),0,201) AS group_id, n.created_at AS created_at"
        " ORDER BY n.created_at DESC, name LIMIT 5", 5)
    for record in rows:
        print(f"  {inert(record_value(record, 'name'))} (group: {inert(record_value(record, 'group_id'))}, "
              f"created: {inert(record_value(record, 'created_at'))})")


if __name__ == "__main__":
    try:
        asyncio.run(analyze_graph())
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
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
    except BaseException as exc:  # noqa: BLE001 - no traceback: may embed credentials
        # Exception plus any custom BaseException subclass a forged
        # driver/record raises past an except-Exception guard.
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
