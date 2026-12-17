#!/usr/bin/env python3
"""Schema diagnostics over visible objects; driver from explicit env only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import (neo4j_driver_from_env, print_records,
                          read_session, run_read_query)  # noqa: E402
from core.erasure_guard import visible_edge, visible_node  # noqa: E402
from core.text_utils import safe_type_name


def run_diagnostics() -> None:
    driver = neo4j_driver_from_env()
    try:
        with read_session(driver) as session:
            print("--- Query 1: Visible Episodic Nodes ---")
            print_records(run_read_query(session, 
                "MATCH (ep:Episodic) WHERE " + visible_node("ep") +
                " RETURN substring(coalesce(ep.uuid,''),0,201) AS uuid,"
                " labels(ep) AS labels,"
                " substring(coalesce(ep.group_id,''),0,201) AS group_id,"
                " substring(coalesce(ep.name,''),0,201) AS name"
                " ORDER BY uuid LIMIT 3"))

            print("\n--- Query 2: Visible MENTIONS Relationships ---")
            print_records(run_read_query(session, 
                "MATCH (ep:Episodic)-[r:MENTIONS]-(e:Entity) WHERE "
                + visible_edge("r", "ep", "e") +
                " RETURN type(r) AS t, count(*) AS c,"
                " startNode(r) = ep AS is_source_ep, endNode(r) = ep AS is_target_ep"
                " ORDER BY t, is_source_ep, is_target_ep LIMIT 5"))
    finally:
        driver.close()


if __name__ == "__main__":
    try:
        run_diagnostics()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - no traceback: may embed credentials
        print(f"Error: {safe_type_name(exc)}", file=sys.stderr)
        raise SystemExit(1) from None
