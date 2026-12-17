"""Preview/apply provenance migration for legacy derived artifacts.

Default is preview. --apply mutates only READY plans; blocked L3 artifacts stay untouched.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import get_graphiti_client  # noqa: E402
from core.provenance_migration import apply_ready_plan, scan_legacy_derived  # noqa: E402
from core.text_utils import safe_type_name, safe_stderr_print


def _real_isinstance(value, types) -> bool:
    # Real type only: isinstance() consults a hostile __class__
    # property, and a __class__ spoof crashes base-class reads.
    # Honest subclasses still pass and are read through the base
    # class; spoofs attest nothing (scripts/erasure_dry_run mirror).
    return issubclass(type(value), types)


def _safe_key(key) -> str:
    """A JSON object key that cannot raise or forge its spelling."""
    if _real_isinstance(key, str):
        return str.__getitem__(key, slice(0, 512))
    if type(key) is bool:
        return "True" if key else "False"
    if key is None:
        return "None"
    if type(key) is int and abs(key) <= 10**18:
        return int.__str__(key)
    if type(key) is float and key == key and abs(key) != float("inf"):
        return float.__repr__(key)
    return f"<unserialisable {safe_type_name(key)}>"


def _safe_jsonable(value, depth: int = 0, seen=frozenset()):
    """Exact-plain JSON copy; anything else becomes a type placeholder.

    json.dumps(default=str) once let a hostile value's __str__
    (KeyboardInterrupt/SystemExit/RuntimeError + secret), a hostile
    tzinfo, a >4300-digit int and a reference cycle escape verbatim
    (probed 2026-12-17, HOLES=10/13) -- after --apply had already
    written, so the partial report died and a retry could duplicate
    the write. Dict/list subclass hooks also forged the attested
    plan contents, and NaN left as invalid JSON. Only exact
    str/int/float/bool/None/list/tuple/dict survive, read through
    the base class; honest plans (plain shapes from core) are
    byte-identical. No item cap: truncating the plan list would
    silently under-attest a large honest scan.
    """
    if value is None or type(value) is bool:
        return value
    if _real_isinstance(value, str):
        return str.__getitem__(value, slice(0, 100_000))
    if type(value) is int:
        return value if abs(value) <= 10**18 else f"<{safe_type_name(value)}>"
    if type(value) is float:
        return value if value == value and abs(value) != float("inf") else None
    if depth >= 10 or id(value) in seen:
        return f"<{safe_type_name(value)}>"
    seen = seen | {id(value)}
    if _real_isinstance(value, dict):
        return {_safe_key(key): _safe_jsonable(item, depth + 1, seen)
                for key, item in dict.items(value)}
    if _real_isinstance(value, (list, tuple)):
        base = list if _real_isinstance(value, list) else tuple
        return [_safe_jsonable(item, depth + 1, seen)
                for item in base.__iter__(value)]
    return f"<{safe_type_name(value)}>"


def _print_report(payload: dict) -> None:
    # Sanitise first, no default=str: the encoder must never call
    # user code, and allow_nan=False keeps the report strict JSON.
    print(json.dumps(_safe_jsonable(payload), ensure_ascii=False,
                     indent=2, allow_nan=False))


async def run(apply: bool) -> int:
    graphiti = await get_graphiti_client().ensure_ready()
    scanned = await scan_legacy_derived(graphiti)
    if not _real_isinstance(scanned, (list, tuple)):
        # Malformed scan result: fail closed before any apply; a
        # list subclass __iter__/__len__ must not invent plans or
        # a forged not_attempted count either (base-class snapshot).
        raise TypeError("provenance scan must return a list of plans")
    base = list if _real_isinstance(scanned, list) else tuple
    plans = list(base.__iter__(scanned))
    if apply:
        applied = []
        for index, plan in enumerate(plans):
            # Base-class status read: a dict subclass get() once
            # forged READY over a BLOCKED plan and got it applied.
            status = dict.get(plan, "status") if _real_isinstance(plan, dict) else None
            if type(status) is not str or status != "READY":
                applied.append(plan)
                continue
            try:
                applied.append(await apply_ready_plan(graphiti, plan))
            except Exception as exc:  # stop: later plans were not attempted
                failed = dict(dict.items(plan)) if _real_isinstance(plan, dict) else {}
                failed.update(status="APPLY_FAILED",
                              error_type=safe_type_name(exc))
                applied.append(failed)
                _print_report({"mode": "APPLY_PARTIAL", "plans": applied,
                               "not_attempted": len(plans) - index - 1})
                return 1
        plans = applied
    _print_report({"mode": "APPLY" if apply else "DRY_RUN", "plans": plans})
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview or apply legacy provenance migration", allow_abbrev=False)
    parser.add_argument("--apply", action="store_true", help="apply READY plans; default is dry-run")
    args = parser.parse_args()
    return asyncio.run(run(args.apply))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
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
