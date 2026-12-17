#!/usr/bin/env python3
"""Graph health over visible objects; driver from explicit env only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import (bounded_rows, count_text, inert,  # noqa: E402
                          neo4j_driver_from_env, read_session,
                          run_read_query, safe_count)
from core.erasure_guard import visible_edge, visible_node  # noqa: E402
from core.text_utils import safe_type_name


def _count(session, query: str):
    """Exact count or None: bool/float/str/negative/huge driver values
    must not attest a graph size, and a missing row is unknown, not 0."""
    record = run_read_query(session, query).single()
    return safe_count(record[0]) if record is not None else None


def run_health_check() -> None:
    driver = neo4j_driver_from_env()
    try:
        with read_session(driver) as session:
            print("\n=== Graph Health & Connectivity Check (visible) ===\n")
            print("--- 1. General Statistics ---")
            entities = _count(session, "MATCH (e:Entity) WHERE "
                              + visible_node("e") + " RETURN count(e)")
            relations = _count(session, "MATCH (a)-[r:RELATES_TO]->(b) WHERE "
                               + visible_edge("r", "a", "b") + " RETURN count(r)")
            episodes = _count(session, "MATCH (ep:Episodic) WHERE "
                              + visible_node("ep") + " RETURN count(ep)")
            print(f"Entities: {count_text(entities)}")
            print(f"Relations (RELATES_TO): {count_text(relations)}")
            print(f"Episodes: {count_text(episodes)}")

            print("\n--- 2. Connectivity (Bridges) ---")
            bridges = _count(session, "MATCH (a)-[r:SAME_AS]->(b) WHERE "
                             + visible_edge("r", "a", "b") + " RETURN count(r)")
            bridged = _count(session, "MATCH (e:Entity)-[r:SAME_AS]-(other) WHERE "
                             + visible_edge("r", "e", "other")
                             + " RETURN count(DISTINCT e)")
            print(f"Total SAME_AS bridges: {count_text(bridges)}")
            if entities and bridged is not None and bridged <= entities:
                print(f"Entities involved in bridges: {bridged} "
                      f"({bridged / entities * 100:.1f}%)")
            elif entities == 0 and bridged == 0:
                print("Entities: 0")
            else:
                # Contradictory counters (bridged > entities, or unknown)
                # attest no percentage.
                print(f"Entities involved in bridges: {count_text(bridged)}"
                      " (percentage unknown: counters inconsistent)")

            print("\n--- 3. Top Bridged Entities ---")
            result = run_read_query(session, 
                "MATCH (e:Entity)-[r:SAME_AS]-(other) WHERE "
                + visible_edge("r", "e", "other") +
                " RETURN substring(coalesce(e.name,''),0,201) AS name,"
                " substring(coalesce(e.group_id,''),0,201) AS group_id,"
                " count(r) AS degree,"
                " collect(DISTINCT substring(coalesce(other.group_id,''),0,201))[..20]"
                " AS connected_groups"
                " ORDER BY degree DESC, name, group_id LIMIT 5")
            rows, truncated = bounded_rows(result, 5)
            if truncated:
                print("… more rows (not printed, showing first 5)")
            for record in rows:
                raw_groups = record["connected_groups"]
                # Only a real list counts (a string would join its
                # characters as group names), capped at the query's 20.
                group_rows, _ = bounded_rows(
                    raw_groups if isinstance(raw_groups, (list, tuple))
                    else [], 20)
                groups = ", ".join(inert(g) for g in group_rows)
                print(f"- {inert(record['name'])} ({inert(record['group_id'])}): "
                      f"{count_text(record['degree'])} links -> {groups or '?'}")

            print("\n--- 4. Layer Stats ---")
            result = run_read_query(session, 
                "MATCH (e:Entity) WHERE " + visible_node("e") +
                " RETURN substring(coalesce(e.group_id,''),0,201) AS group_id,"
                " count(e) AS count ORDER BY count DESC, group_id LIMIT 100")
            print("Entity counts by layer:")
            rows, truncated = bounded_rows(result, 100)
            if truncated:
                print("… more rows (not printed, showing first 100)")
            for record in rows:
                print(f"  {inert(record['group_id'])}: "
                      f"{count_text(record['count'])}")
    finally:
        driver.close()


if __name__ == "__main__":
    try:
        run_health_check()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - no traceback: may embed credentials
        print(f"Error: {safe_type_name(exc)}", file=sys.stderr)
        raise SystemExit(1) from None
