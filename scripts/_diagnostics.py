"""Shared safety helpers for operator diagnostic/manual scripts.

Diagnostics read the owner's memory graph, so their output is a memory
surface too: erased/quarantined objects must stay invisible (callers add
``core.erasure_guard.visible_node`` to Cypher), stored text must not forge
report lines (inert single-line rendering), output must be bounded, and a
driver must never be created at import time or with a default password.
"""
from __future__ import annotations

import itertools
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Cc/Cf/Cs: newlines, bidi overrides, zero-width marks, lone surrogates.
_UNSAFE = re.compile(r"[\x00-\x1f\x7f-\x9f\u00ad\u061c\u180e\u200b-\u200f"
                     r"\u202a-\u202e\u2060-\u2064\u2066-\u206f\ufeff\ud800-\udfff]")


def _cap(value, field: str, ceiling: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= ceiling:
        raise ValueError(f"{field} must be an int within 1..{ceiling}")
    return value


def inert(value, *, max_len: int = 200) -> str:
    """One inert line for stored/operator text; never raises on dirty rows."""
    max_len = _cap(max_len, "max_len", 10_000)
    if value is None:
        return "?"
    if isinstance(value, bool) or isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return "?"
        return str(value)
    if not isinstance(value, str):
        value = type(value).__name__
    # Cap before regex/split: a huge stored string must not be scanned
    # whole just to render its first line.
    truncated = len(value) > 10_000
    cleaned = " ".join(_UNSAFE.sub(" ", value[:10_000]).split())
    if not cleaned:
        return "?"
    if len(cleaned) > max_len or truncated:
        return cleaned[:max_len] + "…"
    return cleaned


def bounded(value, *, max_items: int = 20, depth: int = 0):
    """Recursively cap a record for printing: items, nesting, string size."""
    max_items = _cap(max_items, "max_items", 10_000)
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise ValueError("depth must be a non-negative int")
    if depth > 4:
        return "…"
    if isinstance(value, dict):
        # islice, not list(...): materialising a huge record to print 20
        # items defeats the cap. Duplicate inert keys are disambiguated
        # instead of silently overwriting an earlier field.
        out = {}
        for k, v in itertools.islice(value.items(), max_items):
            key = inert(k, max_len=80)
            if key in out:
                suffix = 2
                while f"{key}#{suffix}" in out:
                    suffix += 1
                key = f"{key}#{suffix}"
            out[key] = bounded(v, max_items=max_items, depth=depth + 1)
        if len(value) > max_items:
            out["…"] = f"+{len(value) - max_items} more"
        return out
    if isinstance(value, (list, tuple, set, frozenset)):
        out = [bounded(v, max_items=max_items, depth=depth + 1)
               for v in itertools.islice(value, max_items)]
        if len(value) > max_items:
            out.append(f"+{len(value) - max_items} more")
        return out
    if isinstance(value, str):
        return inert(value)
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else "?"
    return inert(value)


def print_records(records, *, max_rows: int = 100) -> None:
    max_rows = _cap(max_rows, "max_rows", 10_000)
    if records is None:
        rows = []
    elif isinstance(records, (str, bytes, dict)):
        raise TypeError("records must be an iterable of records")
    else:
        # Bounded scan: list(records) on an endless driver iterator hangs.
        rows = list(itertools.islice(records, max_rows + 1))
    if not rows:
        print("(no records)")
        return
    for rec in rows[:max_rows]:
        try:
            data = rec.data() if hasattr(rec, "data") else dict(rec)
        except Exception:  # noqa: BLE001 - dirty row must not kill the report
            print("(unreadable record)")
            continue
        print(bounded(data))
    if len(rows) > max_rows:
        print(f"… more rows (not printed, showing first {max_rows})")


def neo4j_driver_from_env():
    """Sync driver from explicit env only: no default URI/user/password.

    A default password silently targets whatever local graph happens to
    accept it; a missing variable must stop the script before any query.
    """
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except Exception:  # noqa: BLE001 - dotenv is optional for diagnostics
        pass
    uri = (os.getenv("NEO4J_URI") or "").strip()
    user = (os.getenv("NEO4J_USER") or "").strip()
    password = os.getenv("NEO4J_PASSWORD") or ""
    if not uri or not user or not password:
        raise SystemExit(
            "NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD must be set "
            "(diagnostics never use a default password)")
    from neo4j import GraphDatabase

    return GraphDatabase.driver(uri, auth=(user, password))


def owner_id() -> str:
    from core.instance import get_instance_user_id

    return get_instance_user_id()
