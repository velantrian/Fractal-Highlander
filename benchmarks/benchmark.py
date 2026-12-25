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
import re
import statistics
import sys
import unicodedata
import time
import uuid
from datetime import datetime, timezone

# Mirror of core.text_utils.safe_type_name: standalone module (import
# must not pull core), pinned by
# tests/test_outer_type_name_log_forging_hardening.py.
_SAFE_TYPE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,127}")


def _real_isinstance(value, types) -> bool:
    # Classify by real type only: isinstance() consults a hostile
    # __class__ property (raising KeyboardInterrupt/SystemExit with a
    # secret, or spoofing str/dict/list so unbound base reads crash).
    return issubclass(type(value), types)


def _class_claim_is_real(value) -> bool:
    # Generic-stream arms must not attest rows invented by an object
    # whose __class__ claim lies about its real type.
    try:
        return value.__class__ is type(value)
    except BaseException:
        return False


def _base_len(value) -> int:
    for base in (str, bytes, list, tuple, set, frozenset, dict):
        if issubclass(type(value), base):
            return base.__len__(value)
    return len(value)


def safe_type_name(value) -> str:
    try:
        name = value.__name__ if _real_isinstance(value, type) else type(value).__name__
    except BaseException:
        return "object"
    if type(name) is not str or not _SAFE_TYPE_NAME.fullmatch(name):
        return "object"
    return name


def safe_stderr_print(text) -> None:
    # Mirror of core.text_utils.safe_stderr_print: standalone module
    # (import must not pull core). Best-effort stderr line for error
    # paths; a broken/hostile sys.stderr must not mask the real error
    # or the intended exit code (2026-12-17 scripts probe 216/216).
    # Only the real stored characters of a str are attested (a str
    # subclass overriding __str__/__format__ forged a fake record
    # carrying a secret), and the line is capped so a huge error
    # cannot flood stderr (probed 2026-12-17: mirrors 6/9 holes,
    # forged record + 5M chars passed through).
    try:
        if _real_isinstance(text, str):
            if type(text) is not str:
                text = str.__getitem__(text, slice(None))
        else:
            # str() of a non-str can itself return a str subclass
            # overriding __str__/__len__ (probed 2026-12-17: forged
            # record + lying-len flood, 8/36) -- rebuild plain too.
            text = str(text)
            if type(text) is not str:
                text = str.__getitem__(text, slice(None))
        if len(text) > 65536:
            text = (text[:65536]
                    + f"...[truncated {len(text) - 65536} chars]")
        print(text, file=sys.stderr)
    except BaseException:
        pass

MAX_ITERATIONS = 100
ADD_TARGET_MS = 1000.0
SEARCH_TARGET_MS = 100.0
DEFAULT_TIMEOUT_S = 180.0
MAX_ERRORS = 1_000_000

# Glyphs that render as blank but are not whitespace/control/format, so a
# category check alone lets "x" + one of these mint a parallel group_id
# that renders exactly like "benchmark-x" (invisible twin partition).
_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")

# Format-Mn (Mongolian FVS, Egyptian mirror/damaged, Khitan filler)
# render as nothing yet are category Mn, so they twin an identity.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))



# Mirror of core.text_utils.MC_VIRAMA_GLYPHS (16): this module is
# standalone (no core import), so the set is copied in full and
# pinned by tests/test_mc_virama_outer_layers_hardening.py.
_MC_VIRAMAS = frozenset(
    "\ua953\ua9c0\u1b44\U000111c0\U00011235\U0001134d\U000116b6\U0001193d"
    "\U0001d165\U0001d16d\u1715\u1734\u1baa\u1bf2\u1bf3\U00011f41"
)


def _is_dirty_label(text: str) -> bool:
    """True if text carries invisible/twin spelling (blank glyphs, private
    use Co, noncharacters Cn, enclosing marks Me, variation selectors,
    non-ASCII spaces, or an NFKC-unstable spelling like fullwidth/NFD)."""
    if unicodedata.normalize("NFKC", text) != text:
        return True
    for ch in text:
        if ch in _BLANK_GLYPHS or ch in _FORMAT_MN or ch in _MC_VIRAMAS or "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef":
            return True
        category = unicodedata.category(ch)
        if category in {"Cc", "Cf", "Cs", "Co", "Cn", "Me", "Zl", "Zp"}:
            return True
        if category == "Zs" and ch != " ":
            return True
    return False


def _has_visible_base(text: str) -> bool:
    # Letters/numbers/other-symbols only: bare "$"/"+" attested a
    # phantom run_id partition.
    return any(
        ch not in _BLANK_GLYPHS and ch not in _MC_VIRAMAS
        and (unicodedata.category(ch)[0] in "LN"
             or unicodedata.category(ch) == "So")
        for ch in text
    )


def _clean_run_id(run_id) -> str:
    # Exact type: a str subclass with a lying strip() must not swap identity.
    if type(run_id) is not str:
        raise ValueError("run_id must be a short single-line label")
    cleaned = run_id.strip()
    if (
        not cleaned
        or len(cleaned) > 64
        # Whitespace/slashes inside the id ("a b/c") mint a group_id that
        # reads as a path / two labels and a search token that can never
        # match as one word; an id is one token, not a phrase or a path.
        or any(ch.isspace() or ch in "/\\" for ch in cleaned)
        or _is_dirty_label(cleaned)
        or not _has_visible_base(cleaned)
    ):
        raise ValueError("run_id must be a short single-line label")
    return cleaned


def _validate_iterations(iterations) -> int:
    if _real_isinstance(iterations, bool) or not _real_isinstance(iterations, int):
        raise TypeError("iterations must be an integer")
    if not 1 <= iterations <= MAX_ITERATIONS:
        raise ValueError(
            f"iterations must be between 1 and {MAX_ITERATIONS} "
            "(each iteration is a real graph write plus model calls)"
        )
    return iterations


def summarize_times(times_ms, *, errors: int = 0) -> dict:
    """Summarise successful-operation timings; empty means no successes."""
    if _real_isinstance(times_ms, (str, bytes, dict)) or times_ms is None \
            or not _class_claim_is_real(times_ms):
        raise TypeError("timings must be an iterable of numbers")
    if _real_isinstance(times_ms, (list, tuple, set, frozenset)):
        base = next(b for b in (list, tuple, set, frozenset)
                    if issubclass(type(times_ms), b))
        iterator = base.__iter__(times_ms)
    else:
        iterator = iter(times_ms)
    times = []
    for value in iterator:
        if len(times) >= 10000:
            raise ValueError("too many timings")
        if type(value) not in (int, float):
            raise TypeError("timings must be numbers")
        try:
            number = float(value)
        except OverflowError:  # e.g. 10**400: a crash is not a verdict
            raise ValueError("timings must be finite and non-negative") from None
        if not math.isfinite(number) or number < 0:
            raise ValueError("timings must be finite and non-negative")
        times.append(number)
    if type(errors) is not int or not 0 <= errors <= MAX_ERRORS:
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


def _result_is_empty(result) -> bool:
    """True when an operation result carries no evidence anything happened.

    ``None``/``False``/empty containers are the shapes a silently-failed
    write or a search that found nothing take; a dict/object reporting an
    error or ``success=False`` is a failure even when it did not raise.
    Unknown non-empty objects (e.g. Graphiti's AddEpisodeResults) count as
    evidence — their internals are the store's business, not the benchmark's.
    """
    if result is None or result is False:
        return True
    if _real_isinstance(result, (str, bytes, list, tuple, set, frozenset)):
        return _base_len(result) == 0
    if _real_isinstance(result, dict):
        if dict.__len__(result) == 0:
            return True
        if dict.get(result, "error") or dict.get(result, "errors"):
            return True
        if dict.get(result, "success") is False or dict.get(result, "ok") is False:
            return True
        # A wrapper dict whose collections are all empty found nothing.
        stored = list(dict.values(result))
        collections = [v for v in stored
                       if _real_isinstance(v, (list, tuple, set, frozenset))]
        return bool(collections) and all(_base_len(v) == 0 for v in collections) \
            and not any(not _real_isinstance(v, (list, tuple, set, frozenset, dict))
                        and v for v in stored)
    # SearchResult-shaped objects: every known collection empty = no hits.
    collections = []
    for name in ("episodes", "entities", "edges", "communities",
                 "results", "items"):
        try:
            collections.append(getattr(result, name, None))
        except BaseException:  # hostile property: no evidence either way
            collections.append(None)
    present = [v for v in collections
               if _real_isinstance(v, (list, tuple, set, frozenset))]
    if present:
        return all(_base_len(v) == 0 for v in present)
    return False


def _consume(task) -> None:
    try:
        if not asyncio.Task.cancelled(task):
            asyncio.Task.exception(task)
    except BaseException:
        pass


async def _bounded_await(awaitable, timeout_s: float):
    """Local mirror of core.driver_bounds.bounded_await (standalone
    module: import must not pull core).

    asyncio.wait_for does not bound a cancel-swallowing operation
    (2026-12-16 probe): it attested a forged result as a timed
    success and hung 7x past the budget, so the benchmark measured
    a success that never happened in time. The abandoned call is
    discarded, never timed; a driver-raised TimeoutError and a
    self-cancel are errors, not budget expiry / caller cancellation.
    """
    seconds = _validate_timeout(timeout_s)
    if _real_isinstance(awaitable, asyncio.Future) and type(awaitable) not in (
            asyncio.Future, asyncio.Task):
        try:
            if _real_isinstance(awaitable, asyncio.Task):
                asyncio.Task.cancel(awaitable)
            else:
                asyncio.Future.cancel(awaitable)
        except BaseException:
            pass
        raise RuntimeError("operation returned an untrusted future type")

    async def _run():
        return await awaitable

    task = asyncio.ensure_future(_run())
    try:
        done, _ = await asyncio.wait({task}, timeout=seconds)
        if task not in done:
            task.cancel()
            done, _ = await asyncio.wait(
                {task}, timeout=min(1.0, seconds / 10))
            if task not in done:
                task.add_done_callback(_consume)
            else:
                _consume(task)
            raise TimeoutError("operation timed out")
    except asyncio.CancelledError:
        task.cancel()
        task.add_done_callback(_consume)
        raise
    try:
        return task.result()
    except asyncio.CancelledError:
        current = asyncio.current_task()
        # Python 3.10 keeps no request counter; there the caller's own
        # cancellation has already been raised out of wait() above.
        cancelling = getattr(current, "cancelling", None)
        if cancelling is not None and cancelling() > 0:
            raise
        raise RuntimeError("operation cancelled") from None
    except TimeoutError:
        raise RuntimeError("operation raised TimeoutError") from None


async def _timed(coro_factory, timeout_s: float = DEFAULT_TIMEOUT_S,
                 *, empty_error: str | None = None):
    """Return (elapsed_ms, error_type_or_None) for one awaited operation.

    A hung operation counts as a TimeoutError instead of hanging the whole
    benchmark; cancellation of the caller still propagates (BaseException).
    Note: a timed-out write may still land server-side — unattestable here,
    and the isolated group_id in the report keeps it identifiable.

    With ``empty_error`` set, a result carrying no evidence (empty search,
    ``None`` from add_episode) counts as that error, never as a timed
    success: a benchmark whose writes are invisible to its own search
    measured a broken pipeline, and used to report errors=0 with a ✓.
    """
    start = time.perf_counter_ns()
    try:
        result = await _bounded_await(coro_factory(), timeout_s)
    except Exception as exc:  # benchmark counts failures, never hides them
        return None, safe_type_name(exc)
    if empty_error is not None and _result_is_empty(result):
        return None, empty_error
    return (time.perf_counter_ns() - start) / 1_000_000, None


def _validate_timeout(timeout_s) -> float:
    if type(timeout_s) not in (int, float):
        raise TypeError("timeout_s must be a number")
    try:
        value = float(timeout_s)
    except OverflowError:
        raise ValueError("timeout_s must be finite and positive") from None
    if not math.isfinite(value) or not 0 < value <= 3600:
        raise ValueError("timeout_s must be finite and positive")
    return value


async def benchmark_operations(
    graphiti, iterations: int = 10, *, run_id: str | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
):
    """Measure add_episode and search inside one isolated benchmark group."""
    iterations = _validate_iterations(iterations)
    timeout_s = _validate_timeout(timeout_s)
    if run_id is None:
        run_id = uuid.uuid4().hex[:12]
    else:
        run_id = _clean_run_id(run_id)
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
            ),
            timeout_s,
            empty_error="EmptyAddResult",
        )
        if error is None:
            add_times.append(elapsed)
        else:
            add_errors.append(error)

    print("⏱️  Benchmarking search...")
    search_times, search_errors = [], []
    for _ in range(iterations * 2):
        elapsed, error = await _timed(
            lambda: graphiti.search(token, group_ids=[group_id], num_results=10),
            timeout_s,
            # The search is scoped to this run's fresh group and token, so
            # an empty result means the episodes just written are not
            # visible — a broken pipeline, not a fast success.
            empty_error="EmptySearchResult",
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
            "empty_results": add_errors.count("EmptyAddResult"),
        },
        "search": {
            **summarize_times(search_times, errors=len(search_errors)),
            "error_types": sorted(set(search_errors)),
            "empty_results": search_errors.count("EmptySearchResult"),
            # Written data was actually seen by search at least once.
            "written_data_visible": bool(search_times),
        },
    }


def _fmt(value) -> str:
    if value is None:
        return "n/a (no successful operations)"
    if type(value) not in (int, float):
        raise ValueError("timing stats must be finite non-negative numbers or None")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError("timing stats must be finite non-negative numbers or None") from None
    if not math.isfinite(number) or number < 0:
        raise ValueError("timing stats must be finite non-negative numbers or None")
    return f"{number:.1f}ms"


def _stat_inconsistencies(stats) -> list[str]:
    """Cross-field invariants a real summarize_times output always obeys.

    Each field alone can be a plausible number while together they are
    impossible (count=0 with avg=5, min=500 > max=2, median above p95):
    such a section used to print with a ✓ verdict. Missing optional
    fields (median/p95/...) are tolerated for older reports; present
    fields must agree with count and with each other.
    """
    problems = []
    count = stats["count"]
    values = {}
    for field in ("avg_ms", "median_ms", "p95_ms", "max_ms", "min_ms"):
        value = stats.get(field)
        _fmt(value)  # forged values (str/nan/bool/huge) still refuse outright
        values[field] = None if value is None else float(value)
    if count == 0:
        if any(v is not None for v in values.values()):
            problems.append("count=0 but timing stats are present")
    else:
        if values["avg_ms"] is None:
            problems.append("count>0 but avg_ms is missing")
    ordered = [values[f] for f in ("min_ms", "median_ms", "p95_ms", "max_ms")
               if values[f] is not None]
    if ordered != sorted(ordered):
        problems.append("min/median/p95/max are out of order")
    avg, lo, hi = values["avg_ms"], values["min_ms"], values["max_ms"]
    if avg is not None and lo is not None and avg < lo - 1e-9:
        problems.append("avg_ms is below min_ms")
    if avg is not None and hi is not None and avg > hi + 1e-9:
        problems.append("avg_ms is above max_ms")
    if count == 1:
        present = [v for v in values.values() if v is not None]
        if present and max(present) - min(present) > 1e-9:
            problems.append("count=1 but timing stats differ")
    errors = stats.get("errors", 0)
    error_types = stats.get("error_types")
    if _real_isinstance(error_types, (list, tuple)):
        if errors == 0 and _base_len(error_types) > 0:
            problems.append("errors=0 but error_types are present")
    empty = stats.get("empty_results")
    if empty is not None and (type(empty) is not int or not 0 <= empty <= errors):
        problems.append("empty_results exceeds errors")
    return problems


def _section(title: str, stats, target_ms: float) -> str:
    if not _real_isinstance(stats, dict) or "count" not in stats or "avg_ms" not in stats:
        raise ValueError(f"results[{title!r}] is malformed")
    avg = stats["avg_ms"]
    _fmt(avg)  # forged avg_ms (str/nan/bool) must not crash or fake a verdict
    if type(stats["count"]) is not int or not 0 <= stats["count"] <= MAX_ERRORS:
        raise ValueError(f"results[{title!r}] count is malformed")
    errors = stats.get("errors", 0)
    if type(errors) is not int or not 0 <= errors <= MAX_ERRORS:
        raise ValueError(f"results[{title!r}] errors is malformed")
    problems = _stat_inconsistencies(stats)
    if problems:
        # Impossible statistics are shown for diagnosis but never earn a
        # ✓: the numbers cannot all describe the same run.
        verdict = "✗ inconsistent statistics"
    elif avg is None:
        verdict = "n/a"
    elif errors:
        # Fast successes alongside failures (incl. empty/invisible
        # results) are not a clean pass.
        verdict = "⚠ errors present"
    else:
        verdict = "✓" if avg < target_ms else "✗"
    error_line = ""
    if errors:
        raw_types = stats.get("error_types") or ["unknown"]
        if not _real_isinstance(raw_types, (list, tuple)):
            raise ValueError(f"results[{title!r}] error_types is malformed")
        base = list if _real_isinstance(raw_types, list) else tuple
        types = ", ".join(
            t[:64] for t in base.__getitem__(raw_types, slice(10))
            if type(t) is str and _has_visible_base(t) and not _is_dirty_label(t)
        ) or "unknown"
        error_line = f"\n      Errors:       {errors} ({types}) — excluded from timings"
    problem_line = ""
    if problems:
        problem_line = (
            "\n      ⚠️ Inconsistent statistics (not a valid run): "
            + "; ".join(problems)
        )
    return f"""    {title} Performance:
      Count:        {stats['count']} successful operations{error_line}{problem_line}
      Average:      {_fmt(avg)}  (target <{target_ms:.0f}ms {verdict})
      Median:       {_fmt(stats.get('median_ms'))}
      P95:          {_fmt(stats.get('p95_ms'))}
      Max:          {_fmt(stats.get('max_ms'))}
      Min:          {_fmt(stats.get('min_ms'))}"""


async def print_report(results):
    """Print performance report. Kept async for caller compatibility."""
    if not _real_isinstance(results, dict):
        raise TypeError("results must be a dict from benchmark_operations")
    add = _section("add_episode", results.get("add_episode"), ADD_TARGET_MS)
    search = _section("search", results.get("search"), SEARCH_TARGET_MS)
    group_id = results.get("group_id", "unknown")
    # The printed group is the erasure handle for the retained synthetic
    # episodes, so it must be attested, not merely clean-looking: a twin
    # or mismatched label ("benchmark-runl" for run "run1", the Cyrillic
    # "benchmark-асе" for run "ace", or a plain "personal") used to print
    # as the isolated group and misdirect removal to another partition.
    # A real run always names group "benchmark-<run_id>" exactly; legacy
    # results without run_id must at least carry that prefix over a clean
    # run-id suffix. Anything else prints "unknown", never the forgery.
    attested = False
    if type(group_id) is str and len(group_id) <= 128 \
            and not _is_dirty_label(group_id) \
            and _has_visible_base(group_id):
        run_id = results.get("run_id")
        if run_id is not None:
            try:
                attested = group_id == f"benchmark-{_clean_run_id(run_id)}"
            except ValueError:
                attested = False
        elif group_id.startswith("benchmark-"):
            try:
                attested = _clean_run_id(
                    group_id[len("benchmark-"):]) == group_id[10:]
            except ValueError:
                attested = False
    if not attested:
        group_id = "unknown"  # never print a forged/twin group label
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

    # Recommendations only from statistics that describe a possible run.
    add_avg = results["add_episode"]["avg_ms"]
    search_avg = results["search"]["avg_ms"]
    if _stat_inconsistencies(results["add_episode"]):
        add_avg = None
    if _stat_inconsistencies(results["search"]):
        search_avg = None
    if add_avg is not None and add_avg > ADD_TARGET_MS:
        print("      • Consider reducing entity extraction complexity")
    if search_avg is not None and search_avg > SEARCH_TARGET_MS:
        # Tool-agnostic: the graph store is a replaceable instrument, so the
        # advice names the retrieval layer, not one vendor's tuning knobs.
        print("      • Check retrieval indices in the current graph store")
        print("      • Consider narrowing the search scope or result count")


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
    try:
        asyncio.run(run_benchmark())
    except KeyboardInterrupt:
        # Genuine Ctrl-C and a forged interrupt with a secret-bearing
        # message both end here; the message is never printed.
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
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
