#!/usr/bin/env python3
"""Debug memory search/context; raw graph probes see visible objects only."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import (bounded_rows, count_text, inert, owner_id,  # noqa: E402
                          record_value, safe_attr)
from core.driver_bounds import bounded_await  # noqa: E402
from core.erasure_guard import visible_node  # noqa: E402
from core.graphiti_client import get_graphiti_client  # noqa: E402
from core.memory_ops import MemoryOps  # noqa: E402
from core.text_utils import safe_type_name, safe_stderr_print

TEST_QUERIES = [
    "Кто такой Марк?",
    "Что ты знаешь про Архетип Марка?",
    "Что ты знаешь про Щит смысла?",
    "Что ты знаешь про План защиты Марка?",
]
ENTITIES_TO_CHECK = ["Марк", "План защиты", "Щит смысла", "Архетип Марка",
                     "Speaker", "User Memory", "персонаж"]

_TIMEOUT_S = 30.0
_MAX_CONTEXT_CHARS = 100_000


def _plain_capped(value, cap: int) -> tuple[str, bool]:
    """(plain str of at most cap chars, was_truncated); never raises.

    Base-class slice/len bypass a str subclass's forged __bool__/
    __len__/__format__, and a non-str (bytes, object) attests as empty
    instead of being repr-interpolated (debug_chat mirror).
    """
    try:
        return str.__getitem__(value, slice(cap)), str.__len__(value) > cap
    except BaseException:  # noqa: BLE001 - dirty result = no context
        return "", False


async def _query(driver, cypher: str, cap: int, **params):
    """Bounded query (2026-12-16 probe): raw execute_query hung
    unbounded and a cancel-swallowing driver attested FORGED rows;
    the abandoned call is discarded, driver TimeoutError/self-cancel
    surface as clean RuntimeError, never as budget expiry."""
    try:
        pending = driver.execute_query(cypher, **params)
    except BaseException:  # noqa: BLE001 - sync raise before bounded_await
        raise RuntimeError("graph query could not be started") from None
    result = await bounded_await(pending, _TIMEOUT_S)
    rows, truncated = bounded_rows(safe_attr(result, "records"), cap)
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
        # safe_attr/count_text/inert: raising properties and hostile
        # __format__/huge-int counts attest as absent/"?", never as a
        # secret-bearing escape or a forged size.
        print(f"Search result: "
              f"{count_text(safe_attr(search_result, 'total_episodes'))} episodes, "
              f"{count_text(safe_attr(search_result, 'total_entities'))} entities")
        context_result = await memory.build_context_for_query(query, max_tokens=2000)
        text, truncated = _plain_capped(safe_attr(context_result, "text"),
                                        _MAX_CONTEXT_CHARS)
        print(f"Context: {len(text)} chars"
              f"{' (truncated)' if truncated else ''}, "
              f"{inert(safe_attr(context_result, 'token_estimate'))} tokens")
        print(f"Context preview: {inert(text, max_len=500)}")


async def debug_neo4j_entities(graphiti) -> None:
    print("\n=== NEO4J ENTITIES DEBUG (visible only) ===")
    driver = safe_attr(graphiti, "driver")
    if driver is None:
        raise RuntimeError("graph driver is not available")
    rows = await _query(
        driver,
        "MATCH (e:Entity) WHERE " + visible_node("e") +
        " RETURN DISTINCT substring(coalesce(e.group_id,''),0,201) AS group_id"
        " ORDER BY group_id LIMIT 20", 20)
    print(f"Entity group_ids: {[inert(record_value(r, 'group_id')) for r in rows]}")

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
            print(f"Entity '{inert(entity_name)}': "
                  f"group_id='{inert(record_value(record, 'group_id'))}', "
                  f"summary='{inert(record_value(record, 'summary'), max_len=100)}'")
        else:
            print(f"Entity '{inert(entity_name)}': NOT FOUND (or not visible)")

    rows = await _query(
        driver,
        "MATCH (n:Episodic) WHERE " + visible_node("n") +
        " RETURN substring(coalesce(n.group_id,''),0,201) AS group_id,"
        " count(*) AS cnt ORDER BY cnt DESC, group_id LIMIT 10", 10)
    print("Episodic group_ids:")
    for record in rows:
        print(f"  {inert(record_value(record, 'group_id'))}: "
              f"{count_text(record_value(record, 'cnt'))}")


async def main() -> None:
    try:
        pending = get_graphiti_client().ensure_ready()
    except BaseException:  # noqa: BLE001 - sync raise before bounded_await
        raise RuntimeError("graph client could not be started") from None
    graphiti = await bounded_await(pending, _TIMEOUT_S)
    await debug_memory_search(graphiti)
    await debug_neo4j_entities(graphiti)


if __name__ == "__main__":
    try:
        asyncio.run(main())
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
