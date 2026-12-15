#!/usr/bin/env python3
"""Audit authorship links over visible episodes only.

Orphan previews are memory content: an erased/quarantined episode must
never reappear here just because it has no AUTHORED edge.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import inert, owner_id  # noqa: E402
from core.erasure_guard import visible_node  # noqa: E402
from core.graphiti_client import get_graphiti_client  # noqa: E402


async def run_audit() -> None:
    print("Connecting to Neo4j...")
    graphiti = await get_graphiti_client().ensure_ready()
    driver = graphiti.driver
    owner = owner_id()

    print("\n=== 1. Existing Authorship Links (visible episodes) ===")
    result = await driver.execute_query(
        "MATCH (u:User)-[:AUTHORED]->(e:Episodic) WHERE " + visible_node("e") +
        " RETURN substring(coalesce(u.user_id,''),0,201) AS user_id,"
        " substring(coalesce(e.group_id,''),0,201) AS group_id, count(*) AS cnt"
        " ORDER BY cnt DESC, user_id, group_id LIMIT 100")
    if not result.records:
        print("No existing AUTHORED relationships found.")
    for record in result.records:
        print(f"User: {inert(record['user_id'])}, Group: {inert(record['group_id'])}, "
              f"Count: {record['cnt']}")

    print("\n=== 2. Orphan Episodes (No Author) Stats (visible) ===")
    result = await driver.execute_query(
        "MATCH (e:Episodic) WHERE " + visible_node("e") +
        " AND NOT EXISTS { MATCH (:User)-[:AUTHORED]->(e) }"
        " RETURN substring(coalesce(e.group_id,''),0,201) AS group_id,"
        " substring(coalesce(e.source_description,''),0,201) AS src, count(*) AS cnt"
        " ORDER BY cnt DESC, group_id, src LIMIT 100")
    if not result.records:
        print("No orphan episodes found.")
    for record in result.records:
        print(f"Group: {inert(record['group_id'])}, Source: {inert(record['src'])}, "
              f"Count: {record['cnt']}")

    print("\n=== 3. Orphan Episodes Examples (Top 10, visible) ===")
    result = await driver.execute_query(
        "MATCH (e:Episodic) WHERE " + visible_node("e") +
        " AND NOT EXISTS { MATCH (:User)-[:AUTHORED]->(e) }"
        " RETURN substring(coalesce(e.uuid,''),0,201) AS uuid,"
        " substring(coalesce(e.group_id,''),0,201) AS group_id,"
        " substring(coalesce(e.source,''),0,201) AS source,"
        " substring(coalesce(e.source_description,''),0,201) AS src,"
        " substring(coalesce(e.content,''),0,121) AS preview"
        " ORDER BY uuid LIMIT 10")
    for record in result.records:
        print(f"UUID: {inert(record['uuid'])}")
        print(f"  Group: {inert(record['group_id'])}")
        print(f"  Source: {inert(record['source'])}, Desc: {inert(record['src'])}")
        print(f"  Preview: {inert(record['preview'], max_len=120)}")
        print("-" * 40)

    print("\n=== 4. Owner <-> Identity Entity Link ===")
    result = await driver.execute_query(
        "MATCH (u:User {user_id:$owner})-[:IS]->(p:Entity) WHERE " + visible_node("p") +
        " RETURN substring(coalesce(p.name,''),0,201) AS name,"
        " substring(coalesce(p.group_id,''),0,201) AS group_id"
        " ORDER BY name, group_id LIMIT 5",
        owner=owner)
    if result.records:
        for record in result.records:
            print(f"Link exists: User({inert(owner)}) -[:IS]-> "
                  f"Entity({inert(record['name'])}) [{inert(record['group_id'])}]")
    else:
        print("Link DOES NOT exist (or identity entity is not visible).")


if __name__ == "__main__":
    try:
        asyncio.run(run_audit())
    except Exception as exc:  # noqa: BLE001 - no traceback: may embed credentials
        print(f"Error during audit: {type(exc).__name__}", file=sys.stderr)
        raise SystemExit(1) from None
