#!/usr/bin/env python3
"""Debug memory search/context; raw graph probes see visible objects only."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import bounded_rows, inert, owner_id  # noqa: E402
from core.driver_bounds import bounded_await  # noqa: E402
from core.erasure_guard import visible_node  # noqa: E402
from core.graphiti_client import get_graphiti_client  # noqa: E402
from core.memory_ops import MemoryOps  # noqa: E402
from core.text_utils import safe_type_name

TEST_QUERIES = [
    "Кто такой Марк?",
    "Что ты знаешь про Архетип Марка?",
    "Что ты знаешь про Щит смысла?",
    "Что ты знаешь про План защиты Марка?",
]
ENTITIES_TO_CHECK = ["Марк", "План защиты", "Щит смысла", "Архетип Марка",
                     "Speaker", "User Memory", "персонаж"]

_TIMEOUT_S = 30.0


async def _query(driver, cypher: str, cap: int, **params):
    """Bounded query (2026-12-16 probe): raw execute_query hung
    unbounded and a cancel-swallowing driver attested FORGED rows;
    the abandoned call is discarded, driver TimeoutError/self-cancel
    surface as clean RuntimeError, never as budget expiry."""
    result = await bounded_await(driver.execute_query(cypher, **params),
                                 _TIMEOUT_S)
    rows, truncated = bounded_rows(result.records, cap)
    if truncated:
        print(f"  … more rows (not printed, showing first {cap})")
    return rows


async def debug_memory_search(graphiti) -> None:
    print("=== MEMORY DEBUG TEST ===")
    memory = MemoryOps(graphiti, owner_id())
    for query in TEST_QUERIES:
        print(f"\n--- Query: {inert(query)} ---")
        search_result = await memory.search_memory(
            query, scopes=["personal", "knowledge", "project"], limit=10)
        print(f"Search result: {search_result.total_episodes} episodes, "
              f"{search_result.total_entities} entities")
        context_result = await memory.build_context_for_query(query, max_tokens=2000)
        text = context_result.text or ""
        print(f"Context: {len(text)} chars, {context_result.token_estimate} tokens")
        print(f"Context preview: {inert(text, max_len=500)}")


async def debug_neo4j_entities(graphiti) -> None:
    print("\n=== NEO4J ENTITIES DEBUG (visible only) ===")
    driver = graphiti.driver
    rows = await _query(
        driver,
        "MATCH (e:Entity) WHERE " + visible_node("e") +
        " RETURN DISTINCT substring(coalesce(e.group_id,''),0,201) AS group_id"
        " ORDER BY group_id LIMIT 20", 20)
    print(f"Entity group_ids: {[inert(r['group_id']) for r in rows]}")

    for entity_name in ENTITIES_TO_CHECK:
        rows = await _query(
            driver,
            "MATCH (e:Entity {name: $name}) WHERE " + visible_node("e") +
            " RETURN substring(coalesce(e.summary,''),0,101) AS summary,"
            " substring(coalesce(e.group_id,''),0,201) AS group_id"
            " ORDER BY group_id LIMIT 1", 1,
            name=entity_name)
        if rows:
            record = rows[0]
            print(f"Entity '{inert(entity_name)}': group_id='{inert(record['group_id'])}', "
                  f"summary='{inert(record['summary'], max_len=100)}'")
        else:
            print(f"Entity '{inert(entity_name)}': NOT FOUND (or not visible)")

    rows = await _query(
        driver,
        "MATCH (n:Episodic) WHERE " + visible_node("n") +
        " RETURN substring(coalesce(n.group_id,''),0,201) AS group_id,"
        " count(*) AS cnt ORDER BY cnt DESC, group_id LIMIT 10", 10)
    print("Episodic group_ids:")
    for record in rows:
        print(f"  {inert(record['group_id'])}: {record['cnt']}")


async def main() -> None:
    graphiti = await bounded_await(get_graphiti_client().ensure_ready(), _TIMEOUT_S)
    await debug_memory_search(graphiti)
    await debug_neo4j_entities(graphiti)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:  # noqa: BLE001 - no traceback: may embed credentials
        print(f"Error: {safe_type_name(exc)}", file=sys.stderr)
        raise SystemExit(1) from None
