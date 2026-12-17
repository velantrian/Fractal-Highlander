#!/usr/bin/env python
"""Read-only report on legacy deleted=true flags: why and how much would be restricted.

  NEO4J_URI=... NEO4J_USER=... NEO4J_PASSWORD=... python scripts/erasure_dry_run.py [--json]

Uses READ-access queries only (Neo4j itself rejects writes in that mode). It never
migrates anything; see docs/ERASURE_VARIANT_B.md.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neo4j import AsyncGraphDatabase, RoutingControl  # noqa: E402

from core.driver_bounds import bounded_await  # noqa: E402
from core.erasure_dry_run import dry_run  # noqa: E402
from core.text_utils import safe_type_name, safe_stderr_print  # noqa: E402


class _Result:
    def __init__(self, records):
        self.records = records


_TIMEOUT_S = 180.0
_CLOSE_TIMEOUT_S = 30.0


class ReadOnlyGraph:
    """Graphiti-shaped adapter whose every statement runs in READ access mode."""

    def __init__(self, driver, database: str = "neo4j"):
        self._driver, self._database = driver, database
        self.driver = self

    async def execute_query(self, query, **params):
        # Bounded (2026-12-16 probe): raw adapter hung unbounded and a
        # cancel-swallowing driver attested forged rows. Caller _rows
        # also bounds; this is defence in depth at the adapter.
        records, _, _ = await bounded_await(self._driver.execute_query(
            query, parameters_=params, database_=self._database,
            routing_=RoutingControl.READ), _TIMEOUT_S)
        return _Result(records)


_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
from core.text_utils import MC_VIRAMA_GLYPHS, safe_type_name

_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils

def _real_isinstance(value, types) -> bool:
    # Real type only: isinstance() consults a hostile __class__
    # property, which escaped RuntimeError/KeyboardInterrupt/
    # SystemExit with a secret verbatim, and a __class__=str/dict/
    # list spoof crashed the unbound base-class reads below with a
    # raw TypeError (2026-12-17 probe, scripts mirror of the core
    # erasure_dry_run fix). Honest subclasses still pass and are
    # read through the base class; spoofs attest nothing.
    return issubclass(type(value), types)


def _safe_jsonable(value, depth: int = 0):
    """Exact-plain JSON copy; anything else becomes a type placeholder.

    json.dumps(default=str) once leaked whatever a hostile object's
    __str__ chose to print, and subclass containers/strings forged
    their content through __getitem__/items hooks. Only exact
    str/int/float/bool/None/list/tuple/dict survive, read through
    the base class; a str subclass is rebuilt from stored chars,
    every other non-plain value attests only its type name.
    """
    if value is None or type(value) is bool:
        return value
    if _real_isinstance(value, str):
        return str.__getitem__(value, slice(0, 100_000))
    if type(value) is int:
        return value if abs(value) <= 10**18 else f"<{safe_type_name(value)}>"
    if type(value) is float:
        return value if value == value and abs(value) != float("inf") else None
    if depth >= 8:
        return f"<{safe_type_name(value)}>"
    if _real_isinstance(value, dict):
        out = {}
        for key, item in list(dict.items(value))[:1000]:
            if _real_isinstance(key, str):
                out[str.__getitem__(key, slice(0, 512))] = \
                    _safe_jsonable(item, depth + 1)
        return out
    if _real_isinstance(value, (list, tuple)):
        base = list if _real_isinstance(value, list) else tuple
        return [_safe_jsonable(item, depth + 1)
                for item in base.__getitem__(value, slice(0, 1000))]
    return f"<{safe_type_name(value)}>"


def _inert(value, cap: int = 200) -> str:
    if _real_isinstance(value, str):
        # Plain rebuild: a str subclass __getitem__ once returned a
        # forged payload instead of the stored characters.
        text = str.__getitem__(value, slice(0, cap * 4))
    elif type(value) in (list, tuple, dict):
        text = json.dumps(_safe_jsonable(value), sort_keys=True)
    else:
        # Non-strings attest only their type, never a __str__ story.
        return f"<{safe_type_name(value)}>"
    cleaned = "".join(
        ch for ch in text[: cap * 4]
        if unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Zl", "Zp", "Me", "Co", "Cn"}
        and ch not in _MC_VIRAMAS and ch not in _BLANK_GLYPHS and ch not in _FORMAT_MN
        and not "\ufe00" <= ch <= "\ufe0f"
        and not "\U000e0100" <= ch <= "\U000e01ef"
    )
    return cleaned[:cap] + ("…" if len(cleaned) > cap else "")


def _count(value) -> str:
    # Exact int only: an int subclass with a lying __str__ once
    # printed its forged payload as the attested count.
    return int.__str__(value) if type(value) is int and 0 <= value <= 10**12 else "UNKNOWN"


def _get(mapping, key):
    """Base-class dict read; a dict subclass .get/__getitem__ once
    forged every report field it was asked for."""
    return dict.get(mapping, key) if _real_isinstance(mapping, dict) else None


def render(report: dict) -> str:
    if not _real_isinstance(report, dict):
        raise TypeError("report must be a dict")
    r = _get(report, "reasons")
    objects = _get(report, "legacy_flagged_objects")
    if _real_isinstance(objects, list):
        # Base-class snapshot: a list subclass __getitem__/__len__
        # must not invent or hide flagged objects.
        total_objects = list.__len__(objects)
        shown = list.__getitem__(objects, slice(0, 100))
    else:
        total_objects, shown = 0, []
    summary = ", ".join(
        f"{_inert(_get(x, 'label'))}/{_inert(_get(x, 'grp'))}={_count(_get(x, 'n'))}"
        for x in shown if _real_isinstance(x, dict)
    ) or "none"
    if total_objects > len(shown):
        summary += f", … (+{total_objects - len(shown)} more)"
    legacy = _get(r, "LEGACY_FLAG_NOT_MIGRATED")
    unknown_kind = _get(r, "UNKNOWN_LINEAGE_DERIVED_KIND")
    lines = [
        f"flagged episodes: {_count(_get(report, 'flagged_episodes'))}; "
        f"flagged objects by label/group: {summary}",
        f"LEGACY_FLAG_NOT_MIGRATED: {_count(_get(legacy, 'objects_hidden_today'))} hidden today; "
        f"{_count(_get(legacy, 'derived_objects_visible_today_that_migration_would_restrict'))} derived objects "
        "still visible that migration would restrict",
        f"AREA_AFTER_MIGRATION: {_inert(_get(r, 'AREA_AFTER_MIGRATION'), 1000)}",
        f"GROUP_WRITE_PAUSE: {_inert(_get(r, 'GROUP_WRITE_PAUSE'))}",
        f"UNKNOWN_LINEAGE_DERIVED_KIND: {_count(_get(unknown_kind, 'total'))} "
        f"({_inert(_get(unknown_kind, 'by_group_and_kind'), 1000)})",
        f"LINEAGE_GAP: {_count(_get(_get(r, 'LINEAGE_GAP'), 'total'))} objects, content UNKNOWN (not read; not restricted; an erasure cannot reach them)",
        f"TOMBSTONE_WITHOUT_SEED: {_count(_get(_get(r, 'TOMBSTONE_WITHOUT_SEED'), 'total'))}",
        f"groups touched after migration: {_inert(_get(report, 'groups_touched_after_migration'), 1000)}; "
        f"untouched: {_inert(_get(report, 'groups_untouched_after_migration'), 1000)}",
        _inert(_get(report, "migration"), 1000),
    ]
    return "\n".join(lines)


async def main(as_json: bool, details: bool) -> int:
    uri, user, password = os.environ.get("NEO4J_URI"), os.environ.get("NEO4J_USER"), os.environ.get("NEO4J_PASSWORD")
    if not (uri and user and password):
        safe_stderr_print("NEO4J_URI, NEO4J_USER and NEO4J_PASSWORD are required (read-only access is enough)")
        return 2
    driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
    try:
        report = await dry_run(ReadOnlyGraph(driver, os.environ.get("NEO4J_DATABASE") or "neo4j"), details=details)
    finally:
        # Bounded close: a hung close must not hang report/exit.
        try:
            await bounded_await(driver.close(), _CLOSE_TIMEOUT_S)
        except Exception:  # noqa: BLE001 - close failure attests nothing
            pass
    print(json.dumps(_safe_jsonable(report), indent=2, sort_keys=True) if as_json else render(report))
    return 0


if __name__ == "__main__":
    try:
        ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
        ap.add_argument("--json", action="store_true")
        ap.add_argument("--details", action="store_true", help="also list the objects (uuid, group, label; no content)")
        args = ap.parse_args()
        raise SystemExit(asyncio.run(main(args.json or args.details, args.details)))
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
