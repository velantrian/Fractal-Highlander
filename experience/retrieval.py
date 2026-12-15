from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Mapping
from itertools import islice

from core.config import get_config
from core.text_utils import is_mixed_script_identifier


SUCCESS_PATTERN_PAGE_SIZE = 50
_MAX_PAGES = 200
_MAX_FILTER_CHARS = 500
_MAX_SCAN_ITEMS = 10_000


def _experience_group_id() -> str:
    return get_config().memory.experience_group_id


def _clean_tool_name(value: str) -> str | None:
    """Canonical tool identity, or None when the name is dirty.

    Mirrors the writer (experience.models._clean_identifier): a tool name
    is one identifier token. Internal whitespace or a Cyrillic/Latin
    homoglyph mix ("g\\u0456t") would otherwise mint a visual twin that
    evades an exact forbidden/available check. Empty-after-strip returns
    "" so callers can skip blanks; casefold (not lower) so STRASSE and
    straße are one identity on both sides of the comparison.
    """
    if len(value) > 200 or any(
        unicodedata.category(c) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for c in value
    ):
        return None
    cleaned = value.strip()
    if not cleaned:
        return ""
    if any(c.isspace() for c in cleaned) or is_mixed_script_identifier(cleaned):
        return None
    return cleaned.casefold()


def _normalized_names(values: Iterable[str] | None) -> set[str] | None:
    """Normalize a tool-name constraint strictly.

    A garbage constraint (int, dict, list with non-strings) must raise, never
    silently coerce: coercing ``[None, True, 123]`` to {"none", "true", "123"}
    once let a pattern look applicable against tools nobody declared.
    """
    if values is None:
        return None
    if isinstance(values, str):
        values = [values]
    if isinstance(values, (dict, bytes)) or not isinstance(values, Iterable):
        raise TypeError("tool names must be a string or an iterable of strings")
    names: set[str] = set()
    scanned = 0
    for value in values:
        scanned += 1
        if scanned > _MAX_SCAN_ITEMS:
            # Empty/duplicate names never grow `names`; without a scan cap
            # an endless iterable hangs the caller forever.
            raise ValueError("too many tool names")
        if len(names) >= 1000:
            raise ValueError("too many tool names")
        if not isinstance(value, str):
            raise TypeError("tool names must be clean short strings")
        cleaned = _clean_tool_name(value)
        if cleaned is None:
            raise TypeError("tool names must be clean short strings")
        if cleaned:
            names.add(cleaned)
    return names


def _bounded_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("limit must be an int")
    return max(1, min(limit, 50))


def _filter_text(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string or None")
    if len(value) > _MAX_FILTER_CHARS or any(
        unicodedata.category(c) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for c in value
    ):
        raise ValueError(f"{field} is too long or contains format/control chars")
    return value


def _recorded_required_tools(pattern: dict) -> tuple[set[str], bool]:
    """Return the full recorded tool footprint and whether it is known.

    `tools` is a read-side projection of ToolCall nodes and may be display-bounded
    or incomplete for legacy rows. `tool_chain` is the TaskRun's recorded chain.
    Applicability therefore uses the union of both sources rather than allowing
    either source to shadow the other.

    Historical empty/missing values remain ambiguous: they may mean a run used no
    tools, or that tool provenance was not recorded. Constrained reuse treats that
    ambiguity as unknown rather than proving an empty requirement set.
    """
    required: set[str] = set()
    for field in ("tools", "tool_chain"):
        raw = pattern.get(field)
        if raw is None:
            continue
        if isinstance(raw, str):
            raw = [raw]
        if isinstance(raw, (dict, bytes)) or not isinstance(raw, Iterable):
            # Corrupt recorded provenance: unknown, so constrained reuse
            # fails closed instead of crashing or inventing tool names.
            return set(), False
        scanned = 0
        for value in raw:
            scanned += 1
            if scanned > _MAX_SCAN_ITEMS:
                return set(), False  # unbounded provenance: unknown
            if value is None:
                continue  # collect() over an OPTIONAL MATCH may yield nulls
            if not isinstance(value, str):
                return set(), False
            cleaned = _clean_tool_name(value)
            if cleaned is None:
                return set(), False  # dirty recorded name: provenance unknown
            if cleaned:
                required.add(cleaned)
    return required, bool(required)


def assess_pattern_applicability(
    pattern: dict,
    *,
    available_tools: Iterable[str] | None = None,
    forbidden_tools: Iterable[str] | None = None,
) -> dict:
    """Return a deterministic environment-applicability assessment.

    This is deliberately narrow: it only reasons about tools recorded on the
    prior TaskRun. It does not claim semantic, causal, or epistemic validity.
    Unknown historical tool provenance fails closed when reuse is constrained.
    """
    available = _normalized_names(available_tools)
    forbidden = _normalized_names(forbidden_tools) or set()
    constrained = available_tools is not None or forbidden_tools is not None
    return _assess(pattern, available, forbidden, constrained)


def _assess(
    pattern: dict,
    available: set[str] | None,
    forbidden: set[str],
    constrained: bool,
) -> dict:
    """Assess against constraints materialised exactly once by the caller.

    Re-normalising per row consumed one-shot iterables: a generator of
    forbidden tools was exhausted by the first pattern, so every later
    pattern passed the forbidden check unchecked (fail-open), and a
    generator of available tools silently dropped valid patterns.
    """
    if not isinstance(pattern, dict):
        raise TypeError("pattern must be a dict")
    required, tool_requirement_known = _recorded_required_tools(pattern)
    missing = (
        sorted(required - available)
        if tool_requirement_known and available is not None
        else []
    )
    blocked = sorted(required & forbidden) if tool_requirement_known else []

    if not constrained:
        applicable = True
        reason = "no environment constraint supplied"
    elif not tool_requirement_known:
        applicable = False
        reason = "tool requirements unknown"
    elif missing or blocked:
        applicable = False
        reason = "recorded tool requirements incompatible with supplied constraints"
    else:
        applicable = True
        reason = "recorded tool requirements compatible with supplied constraints"

    return {
        "applicable": applicable,
        "constrained": constrained,
        "tool_requirement_known": tool_requirement_known,
        "required_tools": sorted(required),
        "missing_tools": missing,
        "forbidden_tools": blocked,
        "reason": reason,
    }


def filter_success_patterns_for_environment(
    patterns: Iterable[dict],
    *,
    available_tools: Iterable[str] | None = None,
    forbidden_tools: Iterable[str] | None = None,
) -> list[dict]:
    """Filter prior success observations before reuse in a constrained environment.

    When no environment constraint is supplied, legacy behavior is preserved.
    When a constraint is supplied, inapplicable or provenance-unknown patterns
    fail closed and every returned row carries an explicit applicability receipt.
    """
    # Materialise constraints once, before touching patterns: a garbage
    # constraint must fail without consuming a one-shot pattern iterable,
    # and a one-shot constraint iterable must apply to every row.
    available = _normalized_names(available_tools)
    forbidden = _normalized_names(forbidden_tools) or set()
    constrained = available_tools is not None or forbidden_tools is not None
    return _filter(patterns, available, forbidden, constrained)


def _filter(
    patterns: Iterable[dict],
    available: set[str] | None,
    forbidden: set[str],
    constrained: bool,
) -> list[dict]:
    if isinstance(patterns, (str, bytes, dict)) or not isinstance(patterns, Iterable):
        raise TypeError("patterns must be an iterable of dicts")
    rows: list[dict] = []
    scanned = 0
    for raw in patterns:
        scanned += 1
        if scanned > _MAX_SCAN_ITEMS:
            raise ValueError("too many patterns")

        if not isinstance(raw, dict):
            raise TypeError("patterns must be an iterable of dicts")
        row = dict(raw)
        # An applicability receipt is minted only by this constrained
        # check; a stored/forged one must never ride through as proof.
        row.pop("applicability", None)
        if constrained:
            assessment = _assess(row, available, forbidden, constrained)
            if not assessment["applicable"]:
                continue
            row["applicability"] = assessment
        rows.append(row)
    return rows


_MAX_ROW_KEYS = 64
_MAX_ROW_TEXT = 100_000  # writer model cap (_TextStr); beyond it is corrupt
_MAX_ROW_LIST = 1_000  # writer tool-call cap
_MAX_ROW_ITEM_TEXT = 2_048


def _bounded_row(record) -> dict | None:
    """Copy one driver row within writer-shaped bounds, or drop it.

    A corrupt/legacy row carrying a multi-megabyte goal or a 100k tool
    list must not blow up the caller's context; truncating silently
    would misstate the record, so an over-bound row is dropped whole.
    """
    items = record.items() if isinstance(record, Mapping) else dict(record).items()
    row: dict = {}
    for key, value in islice(items, _MAX_ROW_KEYS + 1):
        if len(row) >= _MAX_ROW_KEYS:
            return None
        if (
            not isinstance(key, str)
            or len(key) > 128
            or any(unicodedata.category(c) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for c in key)
        ):
            return None
        if isinstance(value, str) and len(value) > _MAX_ROW_TEXT:
            return None
        if isinstance(value, (list, tuple)):
            if len(value) > _MAX_ROW_LIST or any(
                isinstance(item, str) and len(item) > _MAX_ROW_ITEM_TEXT
                for item in value
            ):
                return None
            value = list(value)
        elif isinstance(value, (dict, bytes)):
            return None
        row[key] = value
    return row


def _rows(result) -> list[dict]:
    records = getattr(result, "records", None)
    if isinstance(records, (str, bytes, dict)) or records is None:
        return []
    rows = []
    # Cap records examined, not only rows kept: an endless stream of
    # malformed records never grows `rows` and used to hang forever.
    for record in islice(records, _MAX_SCAN_ITEMS):
        try:
            row = _bounded_row(record)
        except Exception:  # noqa: BLE001 - malformed driver row, skip it
            continue
        if row is not None:
            rows.append(row)
    return rows


def _run_id_key(row) -> str | None:
    run_id = row.get("run_id") if isinstance(row, dict) else None
    if not isinstance(run_id, str) or not run_id.strip():
        return None
    # Writer refuses mixed-script / spaced identifiers; a homoglyph twin
    # run_id is a corrupt identity, not a second distinct run.
    if any(c.isspace() for c in run_id.strip()) or is_mixed_script_identifier(run_id):
        return None
    # Padded / case / invisible variants are one identity, not fresh rows.
    return "".join(
        ch for ch in run_id.strip().casefold()
        if unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Zl", "Zp"}
    ) or None


async def _read_success_pattern_page(
    graphiti,
    *,
    task_type: str | None,
    context_hash: str | None,
    offset: int,
    page_size: int,
) -> list[dict]:
    result = await graphiti.driver.execute_query(
        """
        MATCH (tr:TaskRun)
        WHERE tr.group_id = $gid
          AND coalesce(tr.deleted, false) = false
          AND coalesce(tr.erasure_quarantined,false)=false
          AND NOT EXISTS { MATCH (:FractalErasure {target_uuid:tr.uuid}) }
          AND NOT EXISTS { MATCH (tr)-[]->(child) WHERE child.deleted=true }
          AND tr.status = 'success'
          AND ($task_type IS NULL OR tr.task_type = $task_type)
          AND ($ctx IS NULL OR tr.context_hash = $ctx)
        OPTIONAL MATCH (tr)-[:HAS_TOOLCALL]->(tc:ToolCall)
        WITH tr, collect(DISTINCT tc.tool)[0..10] AS tools
        RETURN tr.uuid AS run_id,
               tr.task_type AS task_type,
               tr.goal AS goal,
               tr.repo AS repo,
               tr.project AS project,
               tr.context_hash AS context_hash,
               tr.ended_at AS ended_at,
               tr.duration_ms AS duration_ms,
               tr.quality_score AS quality_score,
               tr.tool_chain AS tool_chain,
               tools AS tools
        ORDER BY tr.ended_at DESC, tr.uuid ASC
        SKIP $offset
        LIMIT $limit
        """,
        gid=_experience_group_id(),
        task_type=_filter_text(task_type, "task_type"),
        ctx=_filter_text(context_hash, "context_hash"),
        offset=max(0, offset) if isinstance(offset, int) and not isinstance(offset, bool) else 0,
        limit=max(1, min(_bounded_limit(page_size), SUCCESS_PATTERN_PAGE_SIZE)),
    )
    return _rows(result)


async def get_success_patterns(
    graphiti,
    *,
    task_type: str | None,
    context_hash: str | None,
    limit: int = 5,
    available_tools: Iterable[str] | None = None,
    forbidden_tools: Iterable[str] | None = None,
):
    """Return recent successful TaskRun records in a matching experience context.

    `status='success'` remains an observed outcome, not a validated lesson. When
    environment constraints are supplied, recorded tool requirements are checked
    before a pattern is returned for reuse.

    Constrained retrieval paginates through the ordered matching history until it
    has collected the requested number of applicable rows or exhausts that history.
    The final result limit is therefore applied after applicability filtering.
    """
    requested_limit = _bounded_limit(limit)
    # Fail fast before any graph read, and materialise one-shot
    # constraint iterables exactly once for every page.
    _filter_text(task_type, "task_type")
    _filter_text(context_hash, "context_hash")
    available = _normalized_names(available_tools)
    forbidden = _normalized_names(forbidden_tools) or set()
    constrained = available_tools is not None or forbidden_tools is not None

    if not constrained:
        page = await _read_success_pattern_page(
            graphiti,
            task_type=task_type,
            context_hash=context_hash,
            offset=0,
            page_size=requested_limit,
        )
        seen: set[str] = set()
        rows = []
        for row in page:
            key = _run_id_key(row)
            if key is None or key in seen:
                # No provable identity: cannot dedupe, must not fill
                # the caller's limit with unidentifiable duplicates.
                continue
            seen.add(key)
            row.pop("applicability", None)
            rows.append(row)
        return rows

    applicable_rows: list[dict] = []
    seen_run_ids: set[str] = set()
    offset = 0

    for _ in range(_MAX_PAGES):
        if len(applicable_rows) >= requested_limit:
            break
        page = await _read_success_pattern_page(
            graphiti,
            task_type=task_type,
            context_hash=context_hash,
            offset=offset,
            page_size=SUCCESS_PATTERN_PAGE_SIZE,
        )
        if not page:
            break

        fresh = []
        for row in page:
            key = _run_id_key(row)
            if key is None or key in seen_run_ids:
                continue
            seen_run_ids.add(key)
            fresh.append(row)
        if not fresh:
            break  # driver is not advancing; do not loop forever

        applicable_rows.extend(_filter(fresh, available, forbidden, constrained))

        offset += len(page)
        if len(page) < SUCCESS_PATTERN_PAGE_SIZE:
            break

    return applicable_rows[:requested_limit]


async def get_antipatterns(
    graphiti,
    *,
    task_type: str | None,
    context_hash: str | None,
    limit: int = 5,
):
    """Group failure patterns by error type and tool-chain hash."""
    _bounded_limit(limit)
    _filter_text(task_type, "task_type")
    _filter_text(context_hash, "context_hash")
    result = await graphiti.driver.execute_query(
        """
        MATCH (tr:TaskRun)
        WHERE tr.group_id = $gid
          AND coalesce(tr.deleted, false) = false
          AND coalesce(tr.erasure_quarantined,false)=false
          AND NOT EXISTS { MATCH (:FractalErasure {target_uuid:tr.uuid}) }
          AND NOT EXISTS { MATCH (tr)-[]->(child) WHERE child.deleted=true }
          AND tr.status IN ['failure','timeout','aborted']
          AND ($task_type IS NULL OR tr.task_type = $task_type)
          AND ($ctx IS NULL OR tr.context_hash = $ctx)
        WITH tr.error_type AS error_type,
             tr.tool_chain_hash AS chain_hash,
             count(*) AS c,
             collect(DISTINCT tr.tool_chain)[0] AS example_chain,
             max(tr.ended_at) AS last_seen
        RETURN error_type, chain_hash, c, example_chain, last_seen
        ORDER BY c DESC, last_seen DESC
        LIMIT $limit
        """,
        gid=_experience_group_id(),
        task_type=_filter_text(task_type, "task_type"),
        ctx=_filter_text(context_hash, "context_hash"),
        limit=_bounded_limit(limit),
    )
    return _rows(result)
