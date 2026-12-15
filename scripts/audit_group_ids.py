#!/usr/bin/env python3
"""Read-only audit of group_id coverage and distributions.

Runs the fixed queries in scripts/audit_group_ids.cypher (aggregate counts
only, no memory content) and prints a bounded, inert report.

Usage:
  docker compose exec -T app python scripts/audit_group_ids.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import inert, print_records  # noqa: E402
from core.migrations import _split_cypher  # noqa: E402

MAX_CYPHER_BYTES = 1_000_000
MAX_STATEMENTS = 100


def _load_statements(path: Path) -> list[str]:
    raw_bytes = path.read_bytes()
    if len(raw_bytes) > MAX_CYPHER_BYTES:
        raise ValueError(f"audit cypher file exceeds {MAX_CYPHER_BYTES} bytes")
    statements = _split_cypher(raw_bytes.decode("utf-8-sig"))
    if len(statements) > MAX_STATEMENTS:
        raise ValueError(f"audit cypher file exceeds {MAX_STATEMENTS} statements")
    return statements


async def main() -> None:
    from core.graphiti_client import get_graphiti_client

    statements = _load_statements(
        Path(__file__).resolve().parent / "audit_group_ids.cypher")
    graphiti = await get_graphiti_client().ensure_ready()
    driver = graphiti.driver
    for i, stmt in enumerate(statements, start=1):
        head = inert(stmt.splitlines()[0] if stmt.splitlines() else "", max_len=90)
        print(f"\n=== [{i}/{len(statements)}] {head} ===")
        res = await driver.execute_query(stmt)
        print_records(getattr(res, "records", None) or [])


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:  # noqa: BLE001 - no traceback: may embed credentials
        print(f"Error: {type(exc).__name__}", file=sys.stderr)
        raise SystemExit(1) from None
