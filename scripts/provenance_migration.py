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
from core.text_utils import safe_type_name


async def run(apply: bool) -> int:
    graphiti = await get_graphiti_client().ensure_ready()
    plans = await scan_legacy_derived(graphiti)
    if apply:
        applied = []
        for index, plan in enumerate(plans):
            if plan.get("status") != "READY":
                applied.append(plan)
                continue
            try:
                applied.append(await apply_ready_plan(graphiti, plan))
            except Exception as exc:  # stop: later plans were not attempted
                applied.append({**plan, "status": "APPLY_FAILED",
                                "error_type": safe_type_name(exc)})
                print(json.dumps({"mode": "APPLY_PARTIAL", "plans": applied,
                                  "not_attempted": len(plans) - index - 1},
                                 ensure_ascii=False, indent=2, default=str))
                return 1
        plans = applied
    print(json.dumps({"mode": "APPLY" if apply else "DRY_RUN", "plans": plans}, ensure_ascii=False, indent=2, default=str))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview or apply legacy provenance migration", allow_abbrev=False)
    parser.add_argument("--apply", action="store_true", help="apply READY plans; default is dry-run")
    args = parser.parse_args()
    return asyncio.run(run(args.apply))


if __name__ == "__main__":
    raise SystemExit(main())
