#!/usr/bin/env python3
"""Analyze visible graph structure (erased/quarantined objects stay hidden)."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import bounded_rows, count_text, inert  # noqa: E402
from core.driver_bounds import bounded_await  # noqa: E402
from core.erasure_guard import visible_edge, visible_node  # noqa: E402
from core.graphiti_client import get_graphiti_client  # noqa: E402
from core.text_utils import safe_type_name

_TIMEOUT_S = 30.0


async def _query(driver, cypher: str, cap: int):
    """Bounded query: a hung driver must not hang diagnostics, and a
    forged endless record stream is capped with truncation said aloud."""
    # bounded_await, not wait_for (2026-12-16 probe): a driver
    # swallowing CancelledError attested forged rows / hung 7x
    # past the budget; the abandoned call is discarded.
    result = await bounded_await(driver.execute_query(cypher), _TIMEOUT_S)
    rows, truncated = bounded_rows(result.records, cap)
    if truncated:
        print(f"  … more rows (not printed, showing first {cap})")
    return rows


async def analyze_graph() -> None:
    print("=== GRAPH ANALYSIS (visible objects only) ===")
    graphiti = await bounded_await(
        get_graphiti_client().ensure_ready(), _TIMEOUT_S)
    driver = graphiti.driver

    print("\n1. Visible node counts by label:")
    rows = await _query(driver,
        "MATCH (n) WHERE " + visible_node("n") +
        " UNWIND labels(n) AS label RETURN label, count(*) AS count"
        " ORDER BY count DESC, label LIMIT 50", 50)
    for record in rows:
        print(f"  {inert(record['label'])}: {count_text(record['count'])}")

    print("\n2. Visible Episodic nodes by name pattern:")
    rows = await _query(driver,
        "MATCH (n:Episodic) WHERE " + visible_node("n") +
        " RETURN substring(coalesce(n.name,''),0,201) AS name, count(*) AS count"
        " ORDER BY count DESC, name LIMIT 10", 10)
    for record in rows:
        print(f"  '{inert(record['name'])}': {count_text(record['count'])}")

    print("\n3. User nodes:")
    rows = await _query(driver,
        "MATCH (u:User) WHERE " + visible_node("u") +
        " RETURN substring(coalesce(u.user_id,''),0,201) AS user_id,"
        " substring(coalesce(u.name,''),0,201) AS name"
        " ORDER BY user_id LIMIT 100", 100)
    for record in rows:
        print(f"  User ID: {inert(record['user_id'])}, Name: {inert(record['name'])}")

    print("\n4. User relationships:")
    rows = await _query(driver,
        "MATCH (u:User)-[r]->(n) WHERE " + visible_edge("r", "u", "n") +
        " RETURN substring(coalesce(u.user_id,''),0,201) AS user_id,"
        " type(r) AS rel, labels(n) AS labels,"
        " substring(coalesce(n.name,''),0,51) AS name, count(*) AS count"
        " ORDER BY count DESC, user_id, rel LIMIT 10", 10)
    for record in rows:
        labels = record["labels"]
        # A string labels value would attest its first character as the
        # node label; only a real list/tuple of labels counts.
        label = (labels[0] if isinstance(labels, (list, tuple)) and labels
                 else "?")
        print(f"  {inert(record['user_id'])} -[{inert(record['rel'])}]-> "
              f"{inert(label)} '{inert(record['name'], max_len=50)}': "
              f"{count_text(record['count'])}")

    print("\n5. Recent visible Episodic nodes:")
    rows = await _query(driver,
        "MATCH (n:Episodic) WHERE n.created_at IS NOT NULL AND " + visible_node("n") +
        " RETURN substring(coalesce(n.name,''),0,201) AS name,"
        " substring(coalesce(n.group_id,''),0,201) AS group_id, n.created_at AS created_at"
        " ORDER BY n.created_at DESC, name LIMIT 5", 5)
    for record in rows:
        print(f"  {inert(record['name'])} (group: {inert(record['group_id'])}, "
              f"created: {inert(record['created_at'])})")


if __name__ == "__main__":
    try:
        asyncio.run(analyze_graph())
    except Exception as exc:  # noqa: BLE001 - no traceback: may embed credentials
        print(f"Error: {safe_type_name(exc)}", file=sys.stderr)
        raise SystemExit(1) from None
