"""Read-only health diagnostics for Fractal Memory.

Every probe is time-bounded: a diagnostic that hangs on a dead database
or provider is worse than one that reports the failure. Error details
carry the exception type only — driver/provider messages can embed
connection URIs with credentials and must not reach a status report.
"""

from __future__ import annotations

import asyncio
import math
import unicodedata
from typing import Any

from core.config import get_config
from core.memory_ops import MemoryOps


def _validate_timeout(value: Any, field: str) -> float:
    # Exact types only: a float subclass __float__ can report 2.0 while
    # storing 1e9/NaN, defeating the bound this validation exists for.
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be a number of seconds")
    seconds = float(value)
    if not math.isfinite(seconds) or not 0 < seconds <= 60:
        raise ValueError(f"{field} must be within (0, 60] seconds")
    return seconds


def _safe_text(value: Any, *, cap: int = 200) -> str:
    """One bounded inert line for a status report: config/model strings
    are operator- or mutation-supplied and must not forge report lines."""
    # Exact str only: a subclass __getitem__ can hand back "clean" for
    # stored forged text, laundering it into the report.
    if type(value) is not str:
        return _safe_text(type(value).__name__, cap=cap)
    # Slice before cleaning: replacement is one-for-one, so scanning a
    # mutated multi-megabyte string to keep 200 chars is pure DoS.
    return "".join(
        ch if unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Zl", "Zp"}
        else "?" for ch in str.__getitem__(value, slice(cap)))


# A total past any plausible graph size is a broken probe, not a fact:
# attesting 10**30 episodes as "ok" forges a healthy report.
_MAX_PLAUSIBLE_TOTAL = 10**12


def _safe_count(value: Any) -> int | None:
    # Exact int: a subclass with lying __le__ attested 10**30 episodes.
    if type(value) is not int:
        return None
    if not 0 <= value <= _MAX_PLAUSIBLE_TOTAL:
        return None
    return value


def _error_details(exc: BaseException) -> list[str]:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return ["TimeoutError: probe exceeded its time budget"]
    # A forged exception class __name__ must not forge report lines.
    return [_safe_text(type(exc).__name__)]


async def collect_memory_status(
    graphiti,
    *,
    deep: bool = False,
    timeout_seconds: float = 2.0,
    deep_timeout_seconds: float = 10.0,
) -> dict[str, Any]:
    """Collect bounded diagnostics without changing graph state.

    `deep=True` adds one semantic retrieval probe and can therefore invoke
    the configured embedding/provider path. Neither mode repairs or mutates
    state, and neither probe may run past its time budget.
    """
    # deep="false"/1 must never silently start the provider-backed probe:
    # only a real bool selects the mode (CY, 2026-12-15).
    if not isinstance(deep, bool):
        raise ValueError("deep must be a bool")
    timeout_seconds = _validate_timeout(timeout_seconds, "timeout_seconds")
    deep_timeout_seconds = _validate_timeout(
        deep_timeout_seconds, "deep_timeout_seconds"
    )
    checks: list[dict[str, Any]] = []

    config = None
    try:
        config = get_config()
        config_errors = config.validate()
        # Exact list/tuple only: a subclass can hide stored errors behind
        # lying __bool__/__iter__/__getitem__ and attest "ok".
        if type(config_errors) in (list, tuple):
            bounded = (
                list.__getitem__(config_errors, slice(20))
                if type(config_errors) is list
                else tuple.__getitem__(config_errors, slice(20))
            )
            checks.append(
                {
                    "name": "configuration",
                    "status": "ok" if len(config_errors) == 0 else "error",
                    "details": [_safe_text(e) for e in bounded],
                }
            )
        else:
            checks.append(
                {
                    "name": "configuration",
                    "status": "error",
                    "details": [_safe_text(config_errors)],
                }
            )
    except Exception as exc:  # noqa: BLE001 - report, do not crash the doctor
        checks.append(
            {
                "name": "configuration",
                "status": "error",
                "details": _error_details(exc),
            }
        )

    try:
        result = await asyncio.wait_for(
            graphiti.driver.execute_query("RETURN 1 AS ok"),
            timeout=timeout_seconds,
        )
        records = getattr(result, "records", None)
        # Exact containers/dict only: subclass __getitem__/get forged
        # ok=1 over a stored ok=0. A real driver Record keeps its get(),
        # and its value is still exact-int validated below.
        first = None
        if type(records) in (list, tuple) and len(records) > 0:
            first = (
                list.__getitem__(records, 0)
                if type(records) is list
                else tuple.__getitem__(records, 0)
            )
        if type(first) is dict:
            ok_value = dict.get(first, "ok")
        elif first is not None and not isinstance(first, dict):
            ok_value = first.get("ok")
        else:
            ok_value = None
        # True == 1 in Python: a boolean must not fake a healthy probe.
        neo4j_ok = type(ok_value) is int and ok_value == 1
        checks.append({"name": "neo4j", "status": "ok" if neo4j_ok else "error"})
    except Exception as exc:  # noqa: BLE001
        checks.append(
            {"name": "neo4j", "status": "error", "details": _error_details(exc)}
        )

    if config is None:
        checks.append(
            {
                "name": "model_policy",
                "status": "error",
                "details": ["configuration unavailable"],
            }
        )
    else:
        try:
            raw_models = {
                "chat_model": config.llm.openai_model,
                "graphiti_model": config.llm.graphiti_openai_model,
                "graphiti_small_model": config.llm.graphiti_openai_small_model,
                "embedding_model": config.llm.embedding_model,
                "recall_mode": config.memory.recall_mode,
            }
            # An empty/garbage model name is a broken policy, not a
            # healthy one: mutated config must not attest "ok" with no
            # model at all.
            # Exact str + base-class strip: a subclass strip() attested
            # an empty model name as present.
            models_ok = all(
                type(v) is str and str.strip(v) for v in raw_models.values()
            )
            checks.append(
                {
                    "name": "model_policy",
                    "status": "ok" if models_ok else "error",
                    "details": {k: _safe_text(v) for k, v in raw_models.items()},
                }
            )
        except Exception as exc:  # noqa: BLE001 - report, do not crash
            checks.append(
                {
                    "name": "model_policy",
                    "status": "error",
                    "details": _error_details(exc),
                }
            )

    if deep:
        try:
            memory = MemoryOps(graphiti, "diagnostic-read-only")
            result = await asyncio.wait_for(
                memory.search_memory(
                    "Fractal Memory diagnostic probe",
                    scopes=["knowledge"],
                    limit=1,
                    timeout_seconds=deep_timeout_seconds,
                ),
                # Outer bound covers provider work outside the graph budget.
                timeout=deep_timeout_seconds + 1.0,
            )
            totals = {
                "episodes": _safe_count(getattr(result, "total_episodes", None)),
                "entities": _safe_count(getattr(result, "total_entities", None)),
                "edges": _safe_count(getattr(result, "total_edges", None)),
                "communities": _safe_count(
                    getattr(result, "total_communities", None)),
            }
            checks.append(
                {
                    "name": "semantic_retrieval",
                    # Garbage totals are a failed probe, not a healthy one
                    # carrying NaN/bool/huge noise into the report.
                    "status": "ok" if all(v is not None for v in totals.values())
                    else "error",
                    "details": totals,
                }
            )
        except Exception as exc:  # noqa: BLE001
            checks.append(
                {
                    "name": "semantic_retrieval",
                    "status": "error",
                    "details": _error_details(exc),
                }
            )
    else:
        checks.append(
            {
                "name": "semantic_retrieval",
                "status": "unprobed",
                "details": ["run memory-status --deep to probe provider-backed retrieval"],
            }
        )

    has_error = any(check["status"] == "error" for check in checks)
    return {
        "status": "error" if has_error else "ok",
        "mode": "deep" if deep else "fast",
        "checks": checks,
        "writes_performed": False,
    }
