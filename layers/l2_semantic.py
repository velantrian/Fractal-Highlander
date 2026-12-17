import asyncio
import logging
import math
import re
import sys
import unicodedata
from collections.abc import Sequence

from core import get_graphiti_client
from core.driver_bounds import bounded_await
from core.erasure_guard import visible_node
from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    is_mixed_script_identifier,
    MC_VIRAMA_GLYPHS,
    safe_type_name,
    safe_stderr_print,
)

logger = logging.getLogger(__name__)


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, 20/20) escaped verbatim
    # with its message, turning a finished build, the original driver
    # error, a fail-closed query answer and a persisted profile into
    # the logger's own exception. Same guard as core.memory_ops/
    # api.jobs/knowledge.ingest. The logger call itself is sync with
    # no await point, so no genuine cancellation is swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001
        pass

# L2 synthesis is allowed to read only these owner-controlled durable namespaces.
# Callers may narrow this set, but may never expand it.
DEFAULT_L2_GROUP_IDS = ("personal", "project", "knowledge", "experience")
MAX_L2_SOURCES_PER_COMMUNITY = 6
MAX_L2_SOURCE_CHARS = 600
MAX_L2_ENTITY_CHARS = 200
MAX_L2_COMMUNITIES = 5
# Post-trust-gate fetch window: far past the render cap, so rows the
# Python re-validation rejects cannot hide a trusted community behind
# a single probe row. A full window means the query may have truncated
# more communities, which the rendering must name as partial.
MAX_L2_FETCH_COMMUNITIES = 51
_build_lock = asyncio.Lock()
# Cc/Cf controls (incl. bidi overrides and zero-width marks), regex-fast.
_CONTROL_RE = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u00ad\u061c\u180e\u200b-\u200f\u2028\u2029"
    r"\u202a-\u202e\u2060-\u2064\u2066-\u206f\u20d0-\u20ff\ufe00-\ufe0f"
    r"\ufeff\ufff9-\ufffb\U000e0100-\U000e01ef]"
)
_MAX_RAW_ID = 4096
_MAX_CONTENT_SCAN = 65536
_QUERY_TIMEOUT_SECONDS = 30.0


def _real_isinstance(value, types) -> bool:
    """isinstance by real type only; hostile __class__ never consulted.

    A provider/caller object whose __class__ property raises
    BaseException+secret escaped verbatim through raw isinstance at
    every L2 surface (2026-12-17 probe, 23/41), and a spoofed
    __class__ == str crashed base-class reads with raw TypeError.
    Honest subclasses still pass and are read via the base class.
    """
    return issubclass(type(value), types)


def _safe_getattr(obj, name: str):
    """Attribute read that never lets caller/provider code speak.

    A graphiti object whose ``driver``/``build_communities`` property
    raises KeyboardInterrupt/SystemExit/RuntimeError escaped both L2
    entry points verbatim with its secret message (2026-12-17 probe,
    6/9) -- before bounded_await could convert it, because these reads
    are synchronous and sit outside it. Sync surface, no await point,
    so a raising attribute is simply absent: the context route then
    fails closed as "driver not found" and the build route refuses
    cleanly. Honest attributes are returned unchanged.
    """
    try:
        return getattr(obj, name, None)
    except BaseException:  # noqa: BLE001 - sync read, no await point
        return None


def _plain_capped(value, cap: int) -> str | None:
    """Plain str from stored characters; subclass hooks never speak.

    A LyingStr("evil").strip() == "personal" must not expand the trust
    allow-list, and a forged entity name must not query another identity.
    Length is read via the base class before any copy.
    """
    if not _real_isinstance(value, str) or str.__len__(value) > cap:
        return None
    return str.__getitem__(value, slice(None))


# Invisible despite a letter/symbol category: Hangul fillers, braille
# pattern blank, object replacement, combining grapheme joiner and Khmer
# inherent vowels. Cn (unassigned, incl. noncharacters) and Co (private
# use) render as nothing or as a local glyph.
_INVISIBLE_BLANKS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so category-C
# refusal missed them; explicit here, not via mixed-script heuristic.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc viramas / musical stems render as nothing alone: «personal»+U+A9C0
# minted a twin group/origin label past _plain_exact trust equality.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _has_invisible(text: str) -> bool:
    return _CONTROL_RE.search(text) is not None or any(
        unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp", "Cn", "Co"}
        or ch in _INVISIBLE_BLANKS or ch in _FORMAT_MN or ch in _MC_VIRAMAS
        for ch in text
    )


def _has_visible_base(text: str) -> bool:
    """A letter/digit/symbol the reader can actually see.

    Combining-only (Mn/Me) and punctuation-only spellings render as
    nothing or as bare punctuation: as an entity name they query a
    phantom, as an id they attest a phantom node, and as source
    content they attest lineage the reader cannot inspect. Blank
    glyphs carry visible categories (U+2800 So, U+3164 Lo), so they
    are excluded explicitly; emoji (So) and Cyrillic/café stay.
    """
    # Letter/digit/other-symbol only: bare «$»/«€»/«+» (Sc/Sm) attested
    # a phantom entity/id/source (same rule as the experience writer).
    return any(
        ch not in _INVISIBLE_BLANKS and ch not in _FORMAT_MN and ch not in _MC_VIRAMAS
        and (unicodedata.category(ch)[0] in "LN"
             or unicodedata.category(ch) == "So")
        for ch in text
    )


def _consume_abandoned(task: "asyncio.Task") -> None:
    try:
        if not asyncio.Task.cancelled(task):
            asyncio.Task.exception(task)
    except BaseException:
        pass


async def _bounded_build(awaitable, timeout_seconds: float):
    """Bound a community build, including budgets past bounded_await's cap.

    bounded_await refuses budgets over 3600s, while maintenance may
    legitimately allow up to 86400s. Long budgets run in <=3600s
    bounded chunks over a shielded exact task of ours, so a build
    swallowing CancelledError can neither attest a forged completion
    after the budget nor hang the caller (and its single-flight lock)
    past it; the abandoned build is cancelled and discarded.
    """
    if timeout_seconds <= 3600.0:
        return await bounded_await(awaitable, timeout_seconds)
    if _real_isinstance(awaitable, asyncio.Future) and type(awaitable) not in (
            asyncio.Future, asyncio.Task):
        try:
            if _real_isinstance(awaitable, asyncio.Task):
                asyncio.Task.cancel(awaitable)
            else:
                asyncio.Future.cancel(awaitable)
        except BaseException:
            pass
        raise RuntimeError("driver call returned an untrusted future type")

    async def _run():
        return await awaitable

    task = asyncio.ensure_future(_run())  # exact Task, ours
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    try:
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError("driver call timed out")
            try:
                return await bounded_await(
                    asyncio.shield(task), min(3600.0, remaining))
            except TimeoutError:
                if loop.time() >= deadline:
                    raise
                continue  # chunk expired, budget has not
    except BaseException:
        task.cancel()
        task.add_done_callback(_consume_abandoned)
        raise


async def trigger_community_build(graphiti, *, timeout_seconds: float = 1800.0):
    """Rebuild Graphiti communities; intended for scheduled maintenance, not requests.

    Bounded and single-flight: a second concurrent build is refused instead of
    racing the first, and a hung build cannot block maintenance forever.
    """
    if (
        type(timeout_seconds) not in (int, float)
        or not math.isfinite(timeout_seconds)
        or not 0 < timeout_seconds <= 86400
    ):
        raise ValueError("timeout_seconds must be finite and in (0, 86400]")
    build = _safe_getattr(graphiti, "build_communities")
    try:
        build_callable = callable(build)
    except BaseException:  # noqa: BLE001 - sync check, no await point
        build_callable = False
    if not build_callable:
        raise TypeError("graphiti.build_communities is required")
    if _build_lock.locked():
        raise RuntimeError("L2 community build already running")
    async with _build_lock:
        try:
            _safe_log("info", "Starting L2 community build...")
            # bounded, not wait_for (2026-12-16 probe): a build
            # swallowing CancelledError attested forged completion
            # after the budget and held the single-flight lock.
            # The call itself is synchronous and sits before
            # _bounded_build: build_communities raising before it
            # returns an awaitable escaped verbatim with its secret
            # (2026-12-17 probe, 4/6: KeyboardInterrupt/SystemExit/
            # custom BaseException/RuntimeError), bypassing the
            # conversion bounded_await owns on the awaitable path.
            # Convert a sync raise to a plain RuntimeError (mirror
            # layers/l3_fractal._execute) -- no await point has run,
            # so no genuine cancellation is swallowed, and the
            # single-flight lock is released by the async with.
            try:
                awaitable = build()
            except BaseException:  # noqa: BLE001 - sync, no await point
                raise RuntimeError(
                    "L2 community build could not be started") from None
            await _bounded_build(awaitable, float(timeout_seconds))
            _safe_log("info", "L2 community build completed.")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Type only: provider/driver errors can embed credentials or URIs.
            _safe_log("error", "Failed to build communities: %s", safe_type_name(exc))
            raise


def _clean_entity_name(entity_name: str) -> str:
    """Reject names that would match everything or forge context structure.

    Cypher ``CONTAINS ''`` matches every Entity, so an empty/blank name would
    pull trusted context for the whole graph instead of one entity.
    """
    plain = _plain_capped(entity_name, _MAX_RAW_ID)
    if plain is None:
        raise ValueError("entity_name must be a string")
    name = plain.strip()
    if not name or len(name) > MAX_L2_ENTITY_CHARS:
        raise ValueError("entity_name must be 1..200 characters")
    if (
        _has_invisible(name)
        or not _has_visible_base(name)
        # A non-plain space (NBSP, ideographic space) renders as the word
        # gap yet queries a different substring: a twin spelling of the
        # same visible entity name. NFKC-unstable spellings (NFD, fullwidth,
        # ligatures) are the same twin; refuse, never canonicalise, so the
        # rendered header attests exactly what was queried.
        or any(unicodedata.category(ch) == "Zs" and ch != " " for ch in name)
        or unicodedata.normalize("NFKC", name) != name
        or any(is_mixed_script_identifier(word) for word in name.split())
    ):
        raise ValueError("entity_name must not contain control characters")
    return name


def _clean_id(value) -> str:
    plain = _plain_capped(value, _MAX_RAW_ID)
    if plain is None:
        return ""
    # No silent canonicalisation: NFKC-folding an NFD/fullwidth stored uuid
    # (or stripping padding) attests a provenance id that is not the stored
    # id, so downstream lookup misses or binds a different node. Require
    # the exact stored string to already be clean and NFKC-stable.
    if (
        not plain
        or len(plain) > 256
        or plain != plain.strip()
        or any(ch.isspace() for ch in plain)
        or _has_invisible(plain)
        or not _has_visible_base(plain)
        or unicodedata.normalize("NFKC", plain) != plain
        or is_mixed_script_identifier(plain)
    ):
        return ""
    return plain


# Visual-twin skeleton for community/source dedupe keys (same registries
# as Observer/access_gate/provenance_persistence, probed 2026-12-16):
# _clean_id refuses mixed-script ids, but pure-script twins passed it and
# casefold keys counted them twice — all-Cyrillic "асе" beside Latin
# "ace", "log1" beside "logl", "O0" beside "00" rendered as two
# communities / two independent owner sources, and both ids entered
# provenance. Upper twins fold before casefold so В/B, Н/H, Т/T survive;
# same-script l/I/1 and O/0 fold too. S/5, Z/2, B/8 and multi-glyph
# rn/m, cl/d stay distinct. Stored/rendered ids verbatim, first wins; a
# single twin-shaped id alone stays valid.
_IDENTITY_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_IDENTITY_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_IDENTITY_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _identity_key(value: str) -> str:
    # Upper/rare fold before NFKC (lunate sigma), as in provenance.
    return unicodedata.normalize(
        "NFKC", value.translate(_IDENTITY_SKELETON_UPPER)
    ).translate(_IDENTITY_SKELETON_UPPER).casefold() \
        .translate(_IDENTITY_SKELETON).translate(_IDENTITY_SAME_SCRIPT)


def _plain_exact(value) -> str | None:
    """Exact plain label (group/origin) or None; no stripping into trust."""
    plain = _plain_capped(value, _MAX_RAW_ID)
    if plain is None or plain != plain.strip() or _has_invisible(plain):
        return None
    return plain


def _render_source(content: str) -> str:
    """Flatten one evidence source to a single inert line.

    Owner text is data, not structure: newlines/bidi controls inside it must
    not forge community headers or extra bullets in the rendered context.
    Head-bounded via the base class: a multi-megabyte field (or a str
    subclass with lying hooks) cannot stall rendering before the cap.
    """
    if not _real_isinstance(content, str):
        return ""
    head = str.__getitem__(content, slice(0, _MAX_CONTENT_SCAN))
    flattened = " ".join(_CONTROL_RE.sub(" ", head).split())
    if _has_invisible(flattened):
        # Private-use/noncharacter/blank glyphs survive the control regex:
        # invisible-only content must render empty, never attest a source
        # the reader cannot see (phantom lineage).
        flattened = " ".join(
            "".join(
                " "
                if unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp", "Cn", "Co"}
                or ch in _INVISIBLE_BLANKS or ch in _FORMAT_MN or ch in _MC_VIRAMAS
                else ch
                for ch in flattened
            ).split()
        )
    # Honest truncation: a source cut at the render cap (or with an
    # unexamined tail beyond the scan bound) must not read as complete
    # evidence — a negation past the cut would silently flip meaning
    # while provenance attests the whole source (probed 2026-12-16).
    truncated = len(flattened) > MAX_L2_SOURCE_CHARS
    if not truncated and str.__len__(content) > _MAX_CONTENT_SCAN:
        tail = str.__getitem__(
            content, slice(_MAX_CONTENT_SCAN, 2 * _MAX_CONTENT_SCAN))
        truncated = any(not ch.isspace() for ch in tail) or (
            str.__len__(content) > 2 * _MAX_CONTENT_SCAN
            and not tail.strip())
    rendered = flattened[:MAX_L2_SOURCE_CHARS]
    if truncated:
        rendered = rendered[:MAX_L2_SOURCE_CHARS - 3] + "..."
    if not _has_visible_base(rendered):
        # Combining-only/punctuation-only content is phantom lineage:
        # it must not enter provenance as a rendered source. Checked
        # after truncation: a visible base beyond the cap is not shown.
        return ""
    return rendered


def _normalize_allowed_groups(allowed_group_ids: Sequence[str] | None) -> list[str]:
    """Return a strict subset of the L2 trust allow-list.

    ``None`` means the documented default set. An explicit empty collection is
    rejected instead of silently reopening all default namespaces.
    """
    if allowed_group_ids is None:
        return list(DEFAULT_L2_GROUP_IDS)

    if _real_isinstance(allowed_group_ids, (str, bytes, dict)):
        raise ValueError("allowed_group_ids must be a collection of group names")
    if _real_isinstance(allowed_group_ids, (list, tuple)) and type(
        allowed_group_ids
    ) not in (list, tuple):
        raise ValueError("allowed_group_ids must be a collection of group names")
    groups = []
    # Bounded scan: an endless/huge iterable must not hang the caller.
    for index, group in enumerate(allowed_group_ids):
        if index >= 100:
            raise ValueError("allowed_group_ids has too many entries")
        plain = _plain_capped(group, _MAX_RAW_ID)
        if plain is None:
            raise ValueError("allowed_group_ids entries must be strings")
        if plain.strip():
            groups.append(plain.strip())
    groups = list(dict.fromkeys(groups))
    if not groups:
        raise ValueError("L2 semantic context requires at least one allowed group")

    unsupported = sorted(set(groups) - set(DEFAULT_L2_GROUP_IDS))
    if unsupported:
        # Count only: echoing raw names would let bidi/newline group ids
        # forge log lines wherever this error is recorded.
        raise ValueError(
            "L2 semantic synthesis cannot expand the trusted group allow-list "
            f"({len(unsupported)} unsupported group(s))"
        )
    return groups


async def get_l2_semantic_context_with_sources(
    graphiti,
    entity_name: str,
    *,
    allowed_group_ids: Sequence[str] | None = None,
) -> tuple[str | None, list[str]]:
    """Retrieve fail-closed owner-derived L2 context with exact source UUIDs.

    Community nodes are structural grouping only; generated Community summaries
    are not treated as trusted semantic input. Every rendered source must be an
    Episodic node with explicit ``origin_class='owner'`` in the same group.
    Missing/unknown origin is therefore denied rather than inferred as trusted.

    ``has_non_owner_source`` is monotonic Entity taint. If Graphiti ever merges a
    derived/untrusted source into an otherwise owner-derived Entity, the whole
    community is excluded from L2 instead of laundering the mixed provenance.
    """
    entity_name = _clean_entity_name(entity_name)
    driver = _safe_getattr(graphiti, "driver")
    if driver is None:
        driver = _safe_getattr(graphiti, "_driver")
    if driver is None:
        return "Graphiti driver not found for L2 context.", []

    allowed_groups = _normalize_allowed_groups(allowed_group_ids)
    query = """
    MATCH (matched:Entity)
    WHERE toLower(matched.name) CONTAINS toLower($name)
      AND """ + visible_node("matched") + """
      AND matched.group_id IN $allowed_groups
    MATCH (c:Community)-[:HAS_MEMBER]->(matched)
    WHERE """ + visible_node("c") + """
      AND c.group_id IN $allowed_groups
      AND c.group_id = matched.group_id
    WITH DISTINCT c
    MATCH (c)-[:HAS_MEMBER]->(member:Entity)
    WHERE """ + visible_node("member") + """
      AND member.group_id = c.group_id
    OPTIONAL MATCH (source:Episodic)-[:MENTIONS]->(member)
    WHERE """ + visible_node("source") + """
    WITH c, member,
         [p IN collect(DISTINCT {
             uuid: source.uuid,
             group_id: source.group_id,
             origin_class: source.origin_class,
             content: substring(coalesce(source.content, source.episode_body, ''), 0, 601)
         }) WHERE p.uuid IS NOT NULL] AS provenance
    WITH c, collect({
        uuid: member.uuid,
        group_id: member.group_id,
        tainted: coalesce(member.has_non_owner_source, false),
        provenance: provenance
    }) AS members
    WHERE all(member IN members WHERE
        member.tainted = false
        AND size(member.provenance) > 0
        AND all(p IN member.provenance WHERE
            p.group_id = c.group_id
            AND p.origin_class = 'owner'
        )
    )
    RETURN c.uuid AS uuid,
           c.group_id AS group_id,
           c.level AS level,
           members AS members
    ORDER BY coalesce(c.level, 0) ASC, c.uuid ASC
    LIMIT """ + str(MAX_L2_FETCH_COMMUNITIES) + """
    """
    # No LIMIT before the trust gate above: a pre-gate limit lets
    # untrusted communities crowd every trusted one out of the fetch,
    # and the context then reads as complete (probed 2026-12-16).

    async def _fetch():
        if hasattr(driver, "execute_query"):
            res = await driver.execute_query(
                query,
                name=entity_name,
                allowed_groups=allowed_groups,
            )
            return res.records
        async with driver.session() as session:
            res = await session.run(
                query,
                name=entity_name,
                allowed_groups=allowed_groups,
            )
            return await res.list()

    try:
        # A hung driver must not hang the fast context route forever.
        # bounded_await, not wait_for (2026-12-16 probe): a driver
        # swallowing CancelledError returned forged records after the
        # budget and they rendered as trusted L2 context with source
        # ids attested; a swallowing loop hung wait_for past it.
        records = await bounded_await(_fetch(), _QUERY_TIMEOUT_SECONDS)
    except asyncio.CancelledError:
        raise  # outer cancellation is not "context unavailable"
    except Exception as exc:
        _safe_log("warning", "L2 community query failed: %s", safe_type_name(exc))
        return "L2 Context: trusted community structure unavailable; rebuild/repair provenance and retry.", []

    if records is None or _real_isinstance(records, (str, bytes, dict)):
        return None, []
    if _real_isinstance(records, (list, tuple)) and type(records) not in (list, tuple):
        return None, []
    try:
        records = iter(records)
    except TypeError:
        return None, []

    lines = [f"🧠 L2 Trusted Context for '{entity_name}':", ""]
    source_ids: list[str] = []
    seen_sources: set[str] = set()
    seen_communities: set[str] = set()

    def _get(obj, key):
        # Dict subclasses can forge get(); read stored values via the base
        # class. A real driver Record is not a dict and keeps its get(),
        # with every value exact-validated below.
        try:
            if _real_isinstance(obj, dict):
                return dict.get(obj, key)
            return obj.get(key) if hasattr(obj, "get") else obj[key]
        except BaseException:  # noqa: BLE001 - sync read, no await point
            return None

    # Bounded scans throughout: driver records/members/provenance are
    # provider-shaped data; an endless or huge container must not hang
    # this synchronous rendering loop. Trust is re-validated in Python,
    # not only in Cypher: a row the query should have excluded (tainted
    # member, non-owner or foreign-group source, missing origin) must
    # never render as trusted context if the driver returns it anyway.
    # Any trust failure excludes the whole community, mirroring the
    # Cypher all(...) gate; only display-malformed items are skipped.
    rendered_communities = 0
    communities_capped = False
    records_seen = 0
    for record_index, record in enumerate(records):
        if record_index >= MAX_L2_FETCH_COMMUNITIES:
            break
        records_seen = record_index + 1
        community_uuid = _clean_id(_get(record, "uuid"))
        community_key = _identity_key(community_uuid)
        # Provenance is one flat id list, so a community twin of an
        # already-attested source (or vice versa below) would attest two
        # ids rendering as one; dedupe across both kinds.
        if (
            not community_uuid
            or community_key in seen_communities
            or community_key in seen_sources
        ):
            continue
        community_group = _plain_exact(_get(record, "group_id"))
        if community_group not in allowed_groups:
            continue
        # Not marked seen yet: a tainted/malformed first row must not poison
        # the uuid and block an honest later row for the same community.
        raw_level = _get(record, "level")
        level = (
            raw_level
            if type(raw_level) is int and 0 <= raw_level <= 100
            else "?"
        )
        members = _get(record, "members")
        if type(members) not in (list, tuple) or not 1 <= len(members) <= 2000:
            continue
        # Collect first: a community enters provenance only if at least one
        # of its sources is actually rendered (no phantom lineage).
        rendered: list[str] = []
        sources_capped = False
        rendered_ids: list[str] = []
        rendered_keys: set[str] = set()
        trusted = True
        for member in members:
            if not _real_isinstance(member, dict):
                trusted = False
                break
            if _get(member, "tainted") is not False:
                trusted = False
                break
            if _plain_exact(_get(member, "group_id")) != community_group:
                trusted = False
                break
            if not _clean_id(_get(member, "uuid")):
                trusted = False
                break
            provenance = _get(member, "provenance")
            if type(provenance) not in (list, tuple) or not 1 <= len(provenance) <= 2000:
                trusted = False
                break
            for item in provenance:
                if not _real_isinstance(item, dict):
                    trusted = False
                    break
                if _plain_exact(_get(item, "origin_class")) != "owner":
                    trusted = False
                    break
                if _plain_exact(_get(item, "group_id")) != community_group:
                    trusted = False
                    break
                source_uuid = _clean_id(_get(item, "uuid"))
                source_key = _identity_key(source_uuid)
                if (
                    not source_uuid
                    or source_key in seen_sources
                    or source_key in seen_communities
                    or source_key == community_key
                    or source_key in rendered_keys
                ):
                    continue
                if len(rendered) >= MAX_L2_SOURCES_PER_COMMUNITY:
                    # Marker only when a distinct source with real
                    # content is actually hidden; duplicates/blanks
                    # past the cap hide nothing.
                    if not sources_capped and _render_source(
                        _get(item, "content")
                    ):
                        sources_capped = True
                    continue
                content = _render_source(_get(item, "content"))
                if not content:
                    continue
                rendered_keys.add(source_key)
                rendered_ids.append(source_uuid)
                rendered.append(f"- {content}")
            if not trusted:
                break
        if not trusted or not rendered:
            continue
        if rendered_communities >= MAX_L2_COMMUNITIES:
            # A further trusted, renderable community exists past the
            # cap (query fetches one probe row): name it instead of
            # letting the context read as complete. It is neither
            # rendered nor attested in provenance.
            communities_capped = True
            break
        seen_communities.add(community_key)
        seen_sources.update(rendered_keys)
        rendered_communities += 1
        source_ids.append(community_uuid)
        source_ids.extend(rendered_ids)
        lines.append(
            f"=== Community {community_uuid[:8]} (Level {level}) ==="
        )
        lines.extend(rendered)
        if sources_capped:
            lines.append("- … (more sources not shown)")
        lines.append("")

    # A full fetch window means the query may have truncated further
    # communities past it: partial, never silently complete/absent.
    window_full = records_seen >= MAX_L2_FETCH_COMMUNITIES
    if not seen_sources:
        if window_full:
            return (
                "L2 Context: partial — no trusted community in the "
                "searched window; more may exist past it.",
                [],
            )
        return None, []
    if communities_capped:
        lines.append("… (more communities not shown)")
    elif window_full:
        lines.append("… (more communities may exist past the search window)")
    return "\n".join(lines).rstrip(), list(dict.fromkeys(source_ids))


async def get_l2_semantic_context(
    graphiti,
    entity_name: str,
    *,
    allowed_group_ids: Sequence[str] | None = None,
) -> str | None:
    """Backward-compatible context-only wrapper with the same trust boundary."""
    context, _ = await get_l2_semantic_context_with_sources(
        graphiti,
        entity_name,
        allowed_group_ids=allowed_group_ids,
    )
    return context


async def test_l2(entity_name: str):
    graphiti_client = get_graphiti_client()
    graphiti = await graphiti_client.ensure_ready()
    context = await get_l2_semantic_context(graphiti, entity_name)
    print(context)


if __name__ == "__main__":
    # No default person: a stale hardcoded name silently reads the wrong
    # identity's context. The operator names the entity explicitly.
    if len(sys.argv) != 2 or not sys.argv[1].strip():
        raise SystemExit("usage: python -m layers.l2_semantic <entity_name>")
    try:
        asyncio.run(test_l2(sys.argv[1]))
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
