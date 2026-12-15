"""Graphiti performance benchmark.

Safety contract (2026-12-15 hardening):
- Writes go to a fresh, isolated ``benchmark-<run_id>`` group, never to the
  default/personal memory scope, and search reads only that group. The old
  version omitted ``group_id`` (polluting the default scope with synthetic
  episodes on every run), omitted the required ``reference_time`` (the live
  call would raise TypeError), and searched the whole graph, so its numbers
  measured other people's data.
- Benchmark episodes are NOT deleted afterwards: safe graph deletion is the
  erasure machinery's job, not a benchmark's. The report names the group so
  the synthetic data stays identifiable and removable through that path.
- Failed operations are counted separately and never averaged into success
  timings; a run where everything failed reports ``None`` stats, not zeros.
"""

import asyncio
import math
import statistics
import unicodedata
import time
import uuid
from datetime import datetime, timezone

MAX_ITERATIONS = 100
ADD_TARGET_MS = 1000.0
SEARCH_TARGET_MS = 100.0


def _validate_iterations(iterations) -> int:
    if isinstance(iterations, bool) or not isinstance(iterations, int):
        raise TypeError("iterations must be an integer")
    if not 1 <= iterations <= MAX_ITERATIONS:
        raise ValueError(
            f"iterations must be between 1 and {MAX_ITERATIONS} "
            "(each iteration is a real graph write plus model calls)"
        )
    return iterations


def summarize_times(times_ms, *, errors: int = 0) -> dict:
    """Summarise successful-operation timings; empty means no successes."""
    if isinstance(times_ms,(str,bytes,dict)) or times_ms is None:
        raise TypeError("timings must be an iterable of numbers")
    times = []
    for value in times_ms:
        if len(times) >= 10000:
            raise ValueError("too many timings")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("timings must be numbers")
        if not math.isfinite(value) or value < 0:
            raise ValueError("timings must be finite and non-negative")
        times.append(float(value))
    if isinstance(errors, bool) or not isinstance(errors, int) or errors < 0:
        raise ValueError("errors must be a non-negative integer")
    if not times:
        return {
            "count": 0,
            "errors": errors,
            "avg_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "max_ms": None,
            "min_ms": None,
        }
    ordered = sorted(times)
    # Nearest-rank p95: the smallest sample at or above the 95th percentile.
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    return {
        "count": len(times),
        "errors": errors,
        "avg_ms": statistics.mean(times),
        "median_ms": statistics.median(times),
        "p95_ms": p95,
        "max_ms": ordered[-1],
        "min_ms": ordered[0],
    }


async def _timed(coro_factory):
    """Return (elapsed_ms, error_type_or_None) for one awaited operation."""
    start = time.perf_counter_ns()
    try:
        await coro_factory()
    except Exception as exc:  # benchmark counts failures, never hides them
        return None, type(exc).__name__
    return (time.perf_counter_ns() - start) / 1_000_000, None


async def benchmark_operations(graphiti, iterations: int = 10, *, run_id: str | None = None):
    """Measure add_episode and search inside one isolated benchmark group."""
    iterations = _validate_iterations(iterations)
    if run_id is None:
        run_id = uuid.uuid4().hex[:12]
    elif (
        not isinstance(run_id, str)
        or not run_id.strip()
        or len(run_id) > 64
        or any(unicodedata.category(ch) in {"Cc","Cf","Cs","Zl","Zp"} for ch in run_id)
    ):
        raise ValueError("run_id must be a short single-line label")
    run_id = run_id.strip()
    group_id = f"benchmark-{run_id}"
    token = f"fractalbenchmark{run_id}"

    print("⏱️  Benchmarking add_episode...")
    add_times, add_errors = [], []
    for i in range(iterations):
        elapsed, error = await _timed(
            lambda i=i: graphiti.add_episode(
                name=f"Benchmark Episode {run_id} {i}",
                episode_body=f"{token} benchmark message number {i}",
                source_description="benchmark",
                reference_time=datetime.now(timezone.utc),
                group_id=group_id,
            )
        )
        if error is None:
            add_times.append(elapsed)
        else:
            add_errors.append(error)

    print("⏱️  Benchmarking search...")
    search_times, search_errors = [], []
    for _ in range(iterations * 2):
        elapsed, error = await _timed(
            lambda: graphiti.search(token, group_ids=[group_id], num_results=10)
        )
        if error is None:
            search_times.append(elapsed)
        else:
            search_errors.append(error)

    return {
        "run_id": run_id,
        "group_id": group_id,
        "add_episode": {
            **summarize_times(add_times, errors=len(add_errors)),
            "error_types": sorted(set(add_errors)),
        },
        "search": {
            **summarize_times(search_times, errors=len(search_errors)),
            "error_types": sorted(set(search_errors)),
        },
    }


def _fmt(value) -> str:
    if value is None:
        return "n/a (no successful operations)"
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("timing stats must be finite non-negative numbers or None")
    return f"{value:.1f}ms"


def _section(title: str, stats, target_ms: float) -> str:
    if not isinstance(stats, dict) or "count" not in stats or "avg_ms" not in stats:
        raise ValueError(f"results[{title!r}] is malformed")
    avg = stats["avg_ms"]
    _fmt(avg)  # forged avg_ms (str/nan/bool) must not crash or fake a verdict
    if isinstance(stats["count"], bool) or not isinstance(stats["count"], int) or stats["count"] < 0:
        raise ValueError(f"results[{title!r}] count is malformed")
    verdict = "n/a" if avg is None else ("✓" if avg < target_ms else "✗")
    errors = stats.get("errors", 0)
    if isinstance(errors, bool) or not isinstance(errors, int) or errors < 0:
        raise ValueError(f"results[{title!r}] errors is malformed")
    error_line = ""
    if errors:
        raw_types = stats.get("error_types") or ["unknown"]
        if not isinstance(raw_types, (list, tuple)):
            raise ValueError(f"results[{title!r}] error_types is malformed")
        types = ", ".join(
            t[:64] for t in raw_types[:10]
            if isinstance(t, str) and not any(unicodedata.category(c) in {"Cc","Cf","Cs"} for c in t)
        ) or "unknown"
        error_line = f"\n      Errors:       {errors} ({types}) — excluded from timings"
    return f"""    {title} Performance:
      Count:        {stats['count']} successful operations{error_line}
      Average:      {_fmt(avg)}  (target <{target_ms:.0f}ms {verdict})
      Median:       {_fmt(stats.get('median_ms'))}
      P95:          {_fmt(stats.get('p95_ms'))}
      Max:          {_fmt(stats.get('max_ms'))}
      Min:          {_fmt(stats.get('min_ms'))}"""


async def print_report(results):
    """Print performance report. Kept async for caller compatibility."""
    if not isinstance(results, dict):
        raise TypeError("results must be a dict from benchmark_operations")
    add = _section("add_episode", results.get("add_episode"), ADD_TARGET_MS)
    search = _section("search", results.get("search"), SEARCH_TARGET_MS)
    group_id = results.get("group_id", "unknown")
    if not isinstance(group_id, str) or len(group_id) > 128 or any(
        unicodedata.category(c) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for c in group_id
    ):
        group_id = "unknown"  # never print a forged multi-line group label
    print(
        f"""
    📊 PERFORMANCE REPORT
    ════════════════════════════════════════════════════════
    Isolated group: {group_id} (synthetic episodes retained there,
    identifiable for removal through the erasure path; not auto-deleted)

{add}

{search}
    """
    )

    add_avg = results["add_episode"]["avg_ms"]
    search_avg = results["search"]["avg_ms"]
    if add_avg is not None and add_avg > ADD_TARGET_MS:
        print("      • Consider reducing entity extraction complexity")
    if search_avg is not None and search_avg > SEARCH_TARGET_MS:
        print("      • Add Neo4j query indices for faster retrieval")
        print("      • Consider increasing Neo4j heap size")


async def run_benchmark(iterations: int = 10):
    _validate_iterations(iterations)  # fail before touching the graph
    # Imported lazily: importing this module must not pull in core/config
    # (and its provider dependencies) just to summarise timings.
    from core import get_graphiti_client

    graphiti_client = get_graphiti_client()
    graphiti = await graphiti_client.ensure_ready()
    results = await benchmark_operations(graphiti, iterations=iterations)
    await print_report(results)
    return results


if __name__ == "__main__":
    asyncio.run(run_benchmark())
