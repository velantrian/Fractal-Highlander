#!/usr/bin/env python3
"""Graph health over visible objects; driver from explicit env only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import inert, neo4j_driver_from_env  # noqa: E402
from core.erasure_guard import visible_edge, visible_node  # noqa: E402


def _count(session, query: str) -> int:
    record = session.run(query).single()
    return int(record[0]) if record is not None else 0


def run_health_check() -> None:
    driver = neo4j_driver_from_env()
    try:
        with driver.session() as session:
            print("\n=== Graph Health & Connectivity Check (visible) ===\n")
            print("--- 1. General Statistics ---")
            entities = _count(session, "MATCH (e:Entity) WHERE "
                              + visible_node("e") + " RETURN count(e)")
            relations = _count(session, "MATCH (a)-[r:RELATES_TO]->(b) WHERE "
                               + visible_edge("r", "a", "b") + " RETURN count(r)")
            episodes = _count(session, "MATCH (ep:Episodic) WHERE "
                              + visible_node("ep") + " RETURN count(ep)")
            print(f"Entities: {entities}")
            print(f"Relations (RELATES_TO): {relations}")
            print(f"Episodes: {episodes}")

            print("\n--- 2. Connectivity (Bridges) ---")
            bridges = _count(session, "MATCH (a)-[r:SAME_AS]->(b) WHERE "
                             + visible_edge("r", "a", "b") + " RETURN count(r)")
            bridged = _count(session, "MATCH (e:Entity)-[r:SAME_AS]-(other) WHERE "
                             + visible_edge("r", "e", "other")
                             + " RETURN count(DISTINCT e)")
            print(f"Total SAME_AS bridges: {bridges}")
            if entities > 0:
                print(f"Entities involved in bridges: {bridged} "
                      f"({bridged / entities * 100:.1f}%)")
            else:
                print("Entities: 0")

            print("\n--- 3. Top Bridged Entities ---")
            result = session.run(
                "MATCH (e:Entity)-[r:SAME_AS]-(other) WHERE "
                + visible_edge("r", "e", "other") +
                " RETURN substring(coalesce(e.name,''),0,201) AS name,"
                " substring(coalesce(e.group_id,''),0,201) AS group_id,"
                " count(r) AS degree,"
                " collect(DISTINCT substring(coalesce(other.group_id,''),0,201))[..20]"
                " AS connected_groups"
                " ORDER BY degree DESC, name, group_id LIMIT 5")
            for record in result:
                groups = ", ".join(inert(g) for g in (record["connected_groups"] or []))
                print(f"- {inert(record['name'])} ({inert(record['group_id'])}): "
                      f"{record['degree']} links -> {groups or '?'}")

            print("\n--- 4. Layer Stats ---")
            result = session.run(
                "MATCH (e:Entity) WHERE " + visible_node("e") +
                " RETURN substring(coalesce(e.group_id,''),0,201) AS group_id,"
                " count(e) AS count ORDER BY count DESC, group_id LIMIT 100")
            print("Entity counts by layer:")
            for record in result:
                print(f"  {inert(record['group_id'])}: {record['count']}")
    finally:
        driver.close()


if __name__ == "__main__":
    try:
        run_health_check()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - no traceback: may embed credentials
        print(f"Error: {type(exc).__name__}", file=sys.stderr)
        raise SystemExit(1) from None
