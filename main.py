import argparse
import asyncio
import json
import math
import os
import re
import stat
import sys
import unicodedata
from pathlib import Path

from benchmarks.benchmark import run_benchmark
from core import get_graphiti_client
from core.cancellation import cancel_requests
from core.driver_bounds import bounded_await
from core.instance import get_instance_user_id
from core.memory_doctor import collect_memory_status
from core.memory_import import apply_import_plan, build_import_plan
from core.memory_lifecycle import PromotionSignals, explain_promotion, plan_consolidation
from core.memory_ops import MemoryOps
from core.migrations import apply_migrations
from layers.l1_consolidation import get_l1_context
from layers.l2_semantic import get_l2_semantic_context
from layers.l3_fractal import build_l3_profile, get_l3_fractal_context
from queries.context_builder import build_agent_context
from queries.dedupe import main as dedupe_episodes_main
from queries.dedupe_entities import main as dedupe_entities_main
from queries.quality_check import check_graph_quality
from experience.redaction import redact_text
from queries.search_strategies import test_search_strategies
from visualization.visualization_export import export_to_file, validate_export_path

# CLI boundary bounds (DW-EA, 2026-12-15): validate before any connection,
# never accept abbreviated flags (``--app`` must not mean ``--apply`` on a
# destructive command), and never dump a raw traceback (it can carry
# credential-bearing URIs) to the operator.
_MAX_ENTITY_CHARS = 200
_MAX_QUERY_CHARS = 10_000
_MAX_HOURS = 24 * 365 * 100
_MAX_PURGE_DAYS = 36_500
_MAX_COUNT = 1_000_000_000
_MAX_CONSOLIDATE_BYTES = 16 * 1024 * 1024
# Blank glyphs that render as nothing but are not whitespace/format:
# an entity/query spelled with them is a visually identical twin of the
# honest spelling and must not mint a parallel lookup (2026-12-15).
_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")

# Format-Mn (Mongolian FVS, Egyptian mirror/damaged, Khitan filler)
# render as nothing yet are category Mn, so they twin an identity.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc viramas / musical stems render as nothing on a Latin/Cyrillic base
# yet are category Mc, so a virama suffix minted a twin entity.
from core.text_utils import MC_VIRAMA_GLYPHS, safe_stderr_print, safe_type_name, strict_json_float

_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils
_INT_RE = re.compile(r"-?[0-9]+\Z")

class CliRefusal(SystemExit):
    """Typed operator refusal: the only string-coded exit main() prints.

    Commands raise this instead of SystemExit("Refusing: ..."), so a
    forged SystemExit(secret) from a lower layer is distinguishable
    from an intentional refusal and is sanitised to a type name.
    Still a SystemExit, so direct cmd_* callers keep the old contract.
    """
_FLOAT_RE = re.compile(r"-?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")


def _has_control_or_format(text: str) -> bool:
    # Cf covers bidi overrides, zero-width, tags, variation-selector
    # neighbours and soft hyphen; Cn/Co are unassigned/private-use
    # invisibles; non-ASCII Zs (NBSP & co) is a spacing twin.
    return any(
        ord(ch) < 32
        or ord(ch) == 127
        or ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        or unicodedata.category(ch) in ("Cf", "Cn", "Co")
        or (ch != " " and unicodedata.category(ch) == "Zs")
        for ch in text
    )


def _has_visible_identity(text: str) -> bool:
    # Identity base is L/N/So only: a bare "$"/"+" (Sc/Sm) attested a
    # phantom entity; "$100"/emoji keep their real base.
    return any(
        ch not in _BLANK_GLYPHS
        and (unicodedata.category(ch)[0] in "LN"
             or unicodedata.category(ch) == "So")
        for ch in text
    )


def _entity_arg(value: str) -> str:
    # Exact stored spelling only: padding, NFD/fullwidth twins and
    # invisible suffixes would silently miss (or shadow) the honest
    # entity instead of refusing at the boundary.
    if (
        not value
        or value != value.strip()
        or len(value) > _MAX_ENTITY_CHARS
        or unicodedata.normalize("NFKC", value) != value
        or _has_control_or_format(value)
        or not _has_visible_identity(value)
    ):
        raise argparse.ArgumentTypeError(
            f"entity must be 1..{_MAX_ENTITY_CHARS} visible chars, unpadded, "
            "NFKC-stable, without control/format/invisible characters"
        )
    return value


def _bounded_int(low: int, high: int):
    def parse(value: str) -> int:
        # ASCII digits only: int() also accepts unicode digits,
        # underscores and padding, so the logged command would not
        # show the number that actually ran (purge-days included).
        if len(value) > 20 or not _INT_RE.fullmatch(value):
            raise argparse.ArgumentTypeError(f"expected an integer in [{low}, {high}]")
        number = int(value, 10)
        if not low <= number <= high:
            raise argparse.ArgumentTypeError(f"expected an integer in [{low}, {high}]")
        return number

    return parse


def _finite_float(value: str) -> float:
    if len(value) > 64 or not _FLOAT_RE.fullmatch(value):
        raise argparse.ArgumentTypeError("expected a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("expected a finite number")
    return number


def _safe_error_message(exc: BaseException) -> str:
    # Head-bound before any scan (a multi-MB driver message must not
    # stall the CLI), redact with the shared redaction boundary
    # (password=/api_key:/Bearer/query-token/Basic forms, not only URI
    # userinfo), then neutralise control/format/bidi for the terminal.
    try:
        text = str(exc)
    except Exception:
        text = ""
    if type(text) is not str:
        text = ""
    text = redact_text(text[:4096]) or ""
    text = "".join(
        ch
        if ord(ch) >= 32 and ord(ch) != 127 and unicodedata.category(ch) != "Cf"
        and ch not in _BLANK_GLYPHS and ch not in _FORMAT_MN
        else " "
        for ch in text
    )
    name = safe_type_name(exc)
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", name or ""):
        name = "Error"
    return f"{name}: {text.strip()[:300]}"


async def ensure_graphiti():
    return await get_graphiti_client().ensure_ready()


async def cmd_setup(args):
    graphiti = await ensure_graphiti()
    migration = await apply_migrations(graphiti)
    print("✅ Graphiti/Neo4j готов, индексы созданы")
    if migration["total"]:
        print(
            f"✅ Migrations: applied={migration['applied']} "
            f"skipped={migration['skipped']} total={migration['total']}"
        )


async def cmd_seed(args):
    """Load small demo data through the same canonical ingest path as the app."""
    graphiti = await ensure_graphiti()
    owner = get_instance_user_id()
    memory = MemoryOps(graphiti, owner)
    demo = [
        (
            "project",
            "project_documentation",
            "Fractal Memory uses Neo4j and Graphiti for a local memory service. "
            "The active architecture separates API/MCP/CLI surfaces from the memory service.",
        ),
        (
            "project",
            "decision_log",
            "Decision: prefer Graphiti-native primitives over custom graph mutations and legacy compatibility patches.",
        ),
        (
            "knowledge",
            "team_documentation",
            "Fractal Memory is designed as a local single-owner service with explicit namespace-scoped retrieval.",
        ),
    ]
    for memory_type, source, text in demo:
        result = await memory.ingest_pipeline(
            text,
            source_description=source,
            memory_type=memory_type,
        )
        print(f"✅ {source}: {result['status']} added={result.get('added', 0)} skipped={result.get('skipped', 0)}")

    if args.with_search:
        await cmd_search_demo(args)


async def cmd_clear(args):
    if args.confirm != "CLEAR_ALL_MEMORY":
        raise CliRefusal("Refusing destructive clear: pass --confirm CLEAR_ALL_MEMORY")
    graphiti = await ensure_graphiti()
    # Bounded (2026-12-16 probe): the raw delete was unbounded -- a
    # hanging driver hung the destructive command forever, one
    # swallowing CancelledError attested "Graph cleared" for a delete
    # that never landed in time (indices/migrations then ran on an
    # uncleared graph), and driver errors leaked their bolt URI.
    # 180s matches the other driver boundaries; a timed-out delete is
    # "unknown, reconcile" (it may still land; re-running clear is
    # idempotent), never attested as cleared.
    try:
        awaitable = graphiti.driver.execute_query("MATCH (n) DETACH DELETE n")
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and cancel_requests(current) > 0:
            raise
        raise RuntimeError("graph clear failed") from None
    except Exception:
        raise RuntimeError("graph clear failed") from None
    try:
        await bounded_await(awaitable, 180.0)
    except TimeoutError:
        raise RuntimeError(
            "graph clear timed out; outcome unknown, re-run to reconcile"
        ) from None
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and cancel_requests(current) > 0:
            raise
        raise RuntimeError("graph clear failed") from None
    except Exception:
        raise RuntimeError("graph clear failed") from None
    await graphiti.build_indices_and_constraints()
    await apply_migrations(graphiti)
    print("🧹 Graph cleared and indices recreated")


async def cmd_migrate(args):
    graphiti = await ensure_graphiti()
    migration = await apply_migrations(graphiti)
    print(
        f"✅ Migrations: applied={migration['applied']} "
        f"skipped={migration['skipped']} total={migration['total']}"
    )


async def cmd_quality(args):
    await check_graph_quality()


async def cmd_search_demo(args):
    await test_search_strategies()


async def cmd_context(args):
    graphiti = await ensure_graphiti()
    context = await build_agent_context(
        graphiti,
        entity_name=args.entity,
        context_size=args.size,
    )
    print(context if context else "⚠️ Сущность не найдена")


async def cmd_l1(args):
    if (
        type(args.query) is not str
        or len(args.query) > _MAX_QUERY_CHARS
        or _has_control_or_format(args.query)
        or not _has_visible_identity(args.query)
    ):
        raise CliRefusal(
            f"Refusing: --query must be <= {_MAX_QUERY_CHARS} visible chars "
            "without control/format/invisible characters"
        )
    graphiti = await ensure_graphiti()
    print(await get_l1_context(graphiti, user_context=args.query, hours_back=args.hours))


async def cmd_l2(args):
    graphiti = await ensure_graphiti()
    summary = await get_l2_semantic_context(graphiti, args.entity)
    print(summary if summary else "⚠️ Сущность не найдена")


async def cmd_l3(args):
    graphiti = await ensure_graphiti()
    print(await get_l3_fractal_context(graphiti, args.entity))


async def cmd_l3_build(args):
    graphiti = await ensure_graphiti()
    profile = await build_l3_profile(
        graphiti,
        args.entity,
        user_id=get_instance_user_id(),
    )
    print(profile if profile else "⚠️ Недостаточно L2 context для L3 profile")


async def cmd_viz_export(args):
    validate_export_path(args.output)  # refuse a bad path before connecting
    await export_to_file(await ensure_graphiti(), filename=args.output)


async def cmd_benchmark(args):
    await run_benchmark()


async def cmd_dedupe_entities(args):
    await dedupe_entities_main(dry_run=not args.apply)


async def cmd_dedupe_episodes(args):
    if args.purge_deleted_days is not None and not args.apply:
        raise CliRefusal("Refusing: --purge-deleted-days only takes effect with --apply; not silently ignoring it")
    await dedupe_episodes_main(
        dry_run=not args.apply,
        purge_days=args.purge_deleted_days if args.apply else None,
    )


async def cmd_memory_status(args):
    status = await collect_memory_status(await ensure_graphiti(), deep=args.deep)
    print(json.dumps(status, ensure_ascii=False, indent=2, allow_nan=False))


async def cmd_memory_import(args):
    plan = build_import_plan(args.path, source_type=args.source_type)
    if not args.apply:
        public = {key: value for key, value in plan.items() if key != "_payload"}
        print(json.dumps(public, ensure_ascii=False, indent=2, allow_nan=False))
        return
    graphiti = await ensure_graphiti()
    memory = MemoryOps(graphiti, get_instance_user_id())
    result = await apply_import_plan(memory, plan, apply=True)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


async def cmd_memory_promote_explain(args):
    explanation = explain_promotion(
        PromotionSignals(
            relevance=args.relevance,
            frequency=args.frequency,
            query_diversity=args.query_diversity,
            recency=args.recency,
            consolidation=args.consolidation,
            conceptual_richness=args.conceptual_richness,
        ),
        origin_class=args.origin_class,
        recall_count=args.recall_count,
        unique_queries=args.unique_queries,
    )
    print(json.dumps(explanation, ensure_ascii=False, indent=2, allow_nan=False))


async def cmd_memory_consolidate_preview(args):
    path = Path(args.path).expanduser().resolve()
    # One fd, non-blocking open, fstat on that fd, bounded read: a
    # path swapped for a FIFO/device after a stat check must not hang
    # the CLI, and a file growing after the size check must not be
    # read whole past the cap.
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        raise CliRefusal(f"Refusing: {path} is not a regular file") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise CliRefusal(f"Refusing: {path} is not a regular file")
        if info.st_size > _MAX_CONSOLIDATE_BYTES:
            raise CliRefusal(f"Refusing: candidate file exceeds {_MAX_CONSOLIDATE_BYTES} bytes")
        chunks = []
        remaining = _MAX_CONSOLIDATE_BYTES + 1
        while remaining > 0:
            chunk = os.read(fd, min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    finally:
        os.close(fd)
    if len(raw) > _MAX_CONSOLIDATE_BYTES:
        raise CliRefusal(f"Refusing: candidate file exceeds {_MAX_CONSOLIDATE_BYTES} bytes")

    def _no_duplicate_keys(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"duplicate key {key!r}")
            obj[key] = value
        return obj

    def _no_constants(name):
        raise ValueError(f"non-JSON constant {name}")

    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_no_constants,
            parse_float=strict_json_float,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise CliRefusal(f"Refusing: candidate file is not valid JSON ({safe_type_name(exc)})") from None
    if isinstance(payload, list):
        candidates = payload
    elif isinstance(payload, dict) and isinstance(payload.get("candidates", []), list):
        candidates = payload.get("candidates", [])
    else:
        raise CliRefusal('Refusing: candidate file must be a JSON list or {"candidates": [...]}')
    try:
        plan = plan_consolidation(candidates)
    except ValueError as exc:
        raise CliRefusal(f"Refusing: {_safe_error_message(exc)}") from None
    print(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False))


def build_parser():
    parser = argparse.ArgumentParser(description="Fractal Memory / Graphiti CLI", allow_abbrev=False)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("setup", allow_abbrev=False, help="Создать индексы/constraints").set_defaults(func=cmd_setup)

    seed = subparsers.add_parser("seed", allow_abbrev=False, help="Загрузить bounded demo data")
    seed.add_argument("--with-search", action="store_true")
    seed.set_defaults(func=cmd_seed)

    subparsers.add_parser("quality", allow_abbrev=False, help="Отчёт по качеству графа").set_defaults(func=cmd_quality)

    clear = subparsers.add_parser("clear", allow_abbrev=False, help="Полностью очистить граф")
    clear.add_argument("--confirm", required=True, help="Точное значение CLEAR_ALL_MEMORY")
    clear.set_defaults(func=cmd_clear)

    subparsers.add_parser("migrate", allow_abbrev=False, help="Применить миграции").set_defaults(func=cmd_migrate)
    subparsers.add_parser("search-demo", allow_abbrev=False, help="Демонстрация поиска").set_defaults(func=cmd_search_demo)

    context = subparsers.add_parser("context", allow_abbrev=False, help="Построить контекст для сущности")
    context.add_argument("entity", type=_entity_arg)
    context.add_argument("--size", choices=["minimal", "medium", "full"], default="full")
    context.set_defaults(func=cmd_context)

    l1 = subparsers.add_parser("l1", allow_abbrev=False, help="L1 recent context")
    l1.add_argument("--query", default="Fractal Memory")
    l1.add_argument("--hours", type=_bounded_int(1, _MAX_HOURS), default=24)
    l1.set_defaults(func=cmd_l1)

    l2 = subparsers.add_parser("l2", allow_abbrev=False, help="L2 semantic communities")
    l2.add_argument("entity", type=_entity_arg)
    l2.set_defaults(func=cmd_l2)

    l3 = subparsers.add_parser("l3", allow_abbrev=False, help="Прочитать latest L3 profile")
    l3.add_argument("entity", type=_entity_arg)
    l3.set_defaults(func=cmd_l3)

    l3_build = subparsers.add_parser("l3-build", allow_abbrev=False, help="Синтезировать bounded L3 profile")
    l3_build.add_argument("entity", type=_entity_arg)
    l3_build.set_defaults(func=cmd_l3_build)

    viz = subparsers.add_parser("viz-export", allow_abbrev=False, help="Экспорт графа для static viewer")
    viz.add_argument("--output", default="static/graph_data.json")
    viz.set_defaults(func=cmd_viz_export)

    subparsers.add_parser("benchmark", allow_abbrev=False, help="Performance benchmark").set_defaults(func=cmd_benchmark)

    dedupe_entities = subparsers.add_parser("dedupe-entities", allow_abbrev=False, help="Namespace-safe Entity dedupe")
    dedupe_entities.add_argument("--apply", action="store_true", help="Без флага только dry-run")
    dedupe_entities.set_defaults(func=cmd_dedupe_entities)

    dedupe_episodes = subparsers.add_parser("dedupe-episodes", allow_abbrev=False, help="Namespace-safe Episodic dedupe")
    dedupe_episodes.add_argument("--apply", action="store_true", help="Без флага только dry-run")
    dedupe_episodes.add_argument(
        "--purge-deleted-days",
        type=_bounded_int(0, _MAX_PURGE_DAYS),
        default=None,
        help="Только вместе с --apply: hard-delete soft-deleted старше N дней",
    )
    dedupe_episodes.set_defaults(func=cmd_dedupe_episodes)

    memory_status = subparsers.add_parser("memory-status", allow_abbrev=False, help="Read-only memory diagnostics")
    memory_status.add_argument(
        "--deep",
        action="store_true",
        help="Probe provider-backed semantic retrieval; may make external provider calls",
    )
    memory_status.set_defaults(func=cmd_memory_status)

    memory_import = subparsers.add_parser("memory-import", allow_abbrev=False, help="Preview/apply isolated external memory import")
    memory_import.add_argument("path")
    memory_import.add_argument("--source-type", default="auto")
    memory_import.add_argument("--apply", action="store_true", help="Without this flag no writes occur")
    memory_import.set_defaults(func=cmd_memory_import)

    promote = subparsers.add_parser("memory-promote-explain", allow_abbrev=False, help="Explain deterministic promotion gates")
    promote.add_argument("--origin-class", choices=["owner", "agent_derived", "untrusted", "system"], default="owner")
    promote.add_argument("--recall-count", type=_bounded_int(0, _MAX_COUNT), default=0)
    promote.add_argument("--unique-queries", type=_bounded_int(0, _MAX_COUNT), default=0)
    promote.add_argument("--relevance", type=_finite_float, default=0.0)
    promote.add_argument("--frequency", type=_finite_float, default=0.0)
    promote.add_argument("--query-diversity", type=_finite_float, default=0.0)
    promote.add_argument("--recency", type=_finite_float, default=0.0)
    promote.add_argument("--consolidation", type=_finite_float, default=0.0)
    promote.add_argument("--conceptual-richness", type=_finite_float, default=0.0)
    promote.set_defaults(func=cmd_memory_promote_explain)

    consolidate = subparsers.add_parser(
        "memory-consolidate-preview",
        allow_abbrev=False,
        help="Plan collect -> patterns -> promotion from a JSON candidate file; never writes",
    )
    consolidate.add_argument("path")
    consolidate.set_defaults(func=cmd_memory_consolidate_preview)

    return parser


def main():
    args = build_parser().parse_args()
    try:
        asyncio.run(args.func(args))
    except KeyboardInterrupt:
        safe_stderr_print("Interrupted")
        raise SystemExit(130) from None
    except CliRefusal as exc:
        # Intentional typed refusal: one sanitised line (the message
        # may carry an operator path), exit 1 as the interpreter did
        # for a string-coded SystemExit. Exact type only: a forged
        # subclass from a lower layer can carry a plain secret that
        # credential redaction would not claim (probe 2026-12-17).
        if type(exc) is not CliRefusal:
            safe_stderr_print(f"❌ {safe_type_name(exc)}")
            raise SystemExit(1) from None
        safe_stderr_print(f"❌ {_safe_error_message(exc).split(': ', 1)[-1]}")
        raise SystemExit(1) from None
    except SystemExit as exc:
        # Numeric/None exit is intentional; a forged string/object
        # code would be printed by the interpreter verbatim.
        if exc.code is None or type(exc.code) is int:
            raise
        safe_stderr_print(f"❌ {safe_type_name(exc)}")
        raise SystemExit(1) from None
    except Exception as exc:
        # One sanitised line, stable exit code, no traceback noise/leaks.
        # KeyError/AttributeError & co escaped the old narrow tuple and
        # dumped a raw traceback (credential-bearing text included).
        safe_stderr_print(f"❌ {_safe_error_message(exc)}")
        raise SystemExit(1) from None
    except BaseException as exc:  # noqa: BLE001 - forged, type only
        # A custom BaseException is never a legitimate CLI error:
        # its message is not even redacted, just the safe type name.
        safe_stderr_print(f"❌ {safe_type_name(exc)}")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
