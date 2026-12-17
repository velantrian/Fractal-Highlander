#!/usr/bin/env python3
"""Full diagnostics over visible entities; driver from explicit env only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import (neo4j_driver_from_env, print_records,
                          read_session, run_read_query, safe_close)  # noqa: E402
from core.erasure_guard import visible_edge, visible_node  # noqa: E402
from core.text_utils import safe_type_name, safe_stderr_print


def run_full_diagnostics() -> None:
    driver = neo4j_driver_from_env()
    try:
        with read_session(driver) as session:
            print("\n--- 1.1 Visible Entity Counts by Layer ---")
            print_records(run_read_query(session, 
                "MATCH (e:Entity) WHERE " + visible_node("e") +
                " RETURN substring(coalesce(e.group_id,''),0,201) AS group_id,"
                " count(*) AS cnt ORDER BY cnt DESC, group_id LIMIT 100"))

            print("\n--- 1.2 Cross-Layer Duplicates (Exact Name Match, visible) ---")
            print_records(run_read_query(session, 
                "MATCH (e:Entity) WHERE e.name IS NOT NULL AND " + visible_node("e") +
                " WITH toLower(trim(e.name)) AS key, collect(e) AS ents,"
                " collect(DISTINCT e.group_id) AS gids"
                " WHERE size(gids) > 1 AND size(ents) > 1"
                " RETURN substring(key,0,201) AS key,"
                " [x IN ents[..20] | {uuid: substring(coalesce(x.uuid,''),0,201),"
                " group_id: substring(coalesce(x.group_id,''),0,201),"
                " name: substring(coalesce(x.name,''),0,201)}] AS entities"
                " ORDER BY key LIMIT 10"))

            print("\n--- 1.3 Existing Visible Entity-Entity Relations ---")
            print_records(run_read_query(session, 
                "MATCH (a)-[r:RELATES_TO]->(b) WHERE " + visible_edge("r", "a", "b") +
                " RETURN count(r) AS relates_to_cnt"))
    finally:
        safe_close(driver)  # hostile close must not replace the report


if __name__ == "__main__":
    try:
        run_full_diagnostics()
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
        # Exception plus any custom BaseException subclass forged
        # driver/record code raises past an except-Exception guard.
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
