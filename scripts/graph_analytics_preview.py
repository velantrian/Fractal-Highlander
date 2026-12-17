"""CLI for side-effect-free graph analytics planning.

This does not require Neo4j GDS and never executes mutate/write modes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.derived_graph import plan_gds_analysis  # noqa: E402
from core.text_utils import safe_type_name, safe_stderr_print  # noqa: E402


# CLI names are bare algorithm labels; the planner allowlists only
# gds.* read procedures, so each label maps to its procedure name.
ALGORITHMS = {
    "louvain": ("community detection", "gds.louvain"),
    "leiden": ("community detection", "gds.leiden"),
    "pagerank": ("centrality", "gds.pageRank"),
    "betweenness": ("centrality", "gds.betweenness"),
    "shortest-path": ("pathfinding", "gds.shortestPath"),
    "link-prediction": ("prediction/research", "gds.linkPrediction"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Preview bounded graph analytics", allow_abbrev=False)
    parser.add_argument("algorithm", choices=sorted(ALGORITHMS))
    parser.add_argument("--mode", choices=["stream", "stats"], default="stream")
    parser.add_argument("--projection", default="ephemeral")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    plan = plan_gds_analysis(
        algorithm=ALGORITHMS[args.algorithm][1],
        mode=args.mode,
        projection=args.projection,
    )
    plan["role"] = ALGORITHMS[args.algorithm][0]
    plan["execution"] = "NOT_RUN"
    plan["predicted_links_are_facts"] = False
    print(json.dumps(plan, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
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
