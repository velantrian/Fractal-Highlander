#!/usr/bin/env python3
"""Live SAME_AS linking check in a fresh isolated group per run."""
import asyncio
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from _diagnostics import bounded_rows, inert, owner_id  # noqa: E402
from core.driver_bounds import bounded_await  # noqa: E402
from core.erasure_guard import visible_edge  # noqa: E402
from core.graphiti_client import get_graphiti_client  # noqa: E402
from core.memory_ops import MemoryOps  # noqa: E402
from core.text_utils import safe_type_name, safe_stderr_print

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

_TIMEOUT_S = 30.0
_EPISODE_TIMEOUT_S = 600.0  # add_episode does LLM extraction; finite anyway


async def test_live_linking() -> None:
    graphiti = await bounded_await(get_graphiti_client().ensure_ready(), _TIMEOUT_S)
    group_id = f"testing-layer-{uuid4().hex}"
    test_text = ("Проект Graphiti использует Neo4j для хранения фрактальной "
                 "памяти. Это тестовое сообщение.")

    print(f"\n--- 1. Adding episode to isolated group {group_id} ---")
    # Timeout = unknown/reconcile, never attested created.
    result = await bounded_await(graphiti.add_episode(
        name="test_linking_episode",
        episode_body=test_text,
        source_description="manual_test",
        reference_time=datetime.now(timezone.utc),
        group_id=group_id,
    ), _EPISODE_TIMEOUT_S)
    episode_uuid = getattr(result, "uuid", None)
    if not episode_uuid and hasattr(result, "episode"):
        episode_uuid = getattr(result.episode, "uuid", None)
    print(f"Episode created: {inert(episode_uuid)}")
    print("Group is retained for inspection; remove it via the erasure path.")

    print("\n--- 2. Checking for SAME_AS bridges created for 'Graphiti' ---")
    # Bounded (2026-12-16 probe): raw query hung unbounded; a
    # cancel-swallowing driver could attest FORGED bridges as SUCCESS.
    res = await bounded_await(graphiti.driver.execute_query(
        "MATCH (e:Entity {name_norm: 'graphiti', group_id: $gid})-[r:SAME_AS]-(other)"
        " WHERE " + visible_edge("r", "e", "other") +
        " RETURN substring(coalesce(e.name,''),0,201) AS name,"
        " substring(coalesce(e.group_id,''),0,201) AS g1,"
        " substring(coalesce(other.name,''),0,201) AS other_name,"
        " substring(coalesce(other.group_id,''),0,201) AS g2"
        " ORDER BY other_name, g2 LIMIT 20",
        gid=group_id), _TIMEOUT_S)
    records, truncated = bounded_rows(res.records, 20)
    if truncated:
        print("  … more bridges (not printed, showing first 20)")
    if records:
        print(f"SUCCESS! Found {len(records)} bridges:")
        for record in records:
            print(f"  [Bridge] {inert(record['name'])}({inert(record['g1'])}) <-> "
                  f"{inert(record['other_name'])}({inert(record['g2'])})")
    else:
        print("No bridges found. Extraction may not have identified 'Graphiti' "
              "as an entity in this run.")

    print("\n--- 3. Verifying Retrieval Expansion ---")
    memory = MemoryOps(graphiti, owner_id())
    search_res = await bounded_await(memory.search_memory(
        "Что такое Graphiti?", scopes=[group_id]), _TIMEOUT_S)
    entities = [e for e in (search_res.entities or []) if isinstance(e, dict)]
    expanded = [e for e in entities if e.get("is_expanded")]
    print(f"Search found {len(entities)} entities, {len(expanded)} are from expansion.")
    for entity in expanded[:20]:
        print(f"  [Expanded Entity] {inert(entity.get('name'))} "
              f"from group {inert(entity.get('group_id'))}")


if __name__ == "__main__":
    try:
        asyncio.run(test_live_linking())
    except KeyboardInterrupt:
        # Genuine Ctrl-C and a forged interrupt with a secret-bearing
        # message both end here; the message is never printed.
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
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
