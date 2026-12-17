import asyncio
import math
import sys
import unicodedata
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from core import get_config, get_graphiti_client
from core.access_gate import _identity_key
from core.driver_bounds import bounded_await
from core.text_utils import (
    IDENTIFIER_BACKSLASH_LOOKALIKES,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_DOT_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MC_VIRAMA_GLYPHS,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    fold_seen_lookalikes,
    has_identifier_dot_lookalike,
    is_mixed_script_identifier,
    safe_type_name,
    safe_stderr_print,
)

_SEARCH_TIMEOUT_SECONDS = 30.0
_MAX_RAW_CHARS = 4096
_MAX_GROUP_ID_CHARS = 512

# Blank/invisible glyphs outside category C: braille blank, Hangul
# fillers, Khmer inherent vowels, object replacement, combining
# grapheme joiner. "personal"+U+2800 renders as "personal" yet minted
# a parallel namespace; Co (private use) / Cn (noncharacter) suffixes
# did the same in report lines and edge identity.
_BLANK_GLYPHS = frozenset(
    "\u2800\u303f\u115f\u1160\u17b4\u17b5\ufffc\u034f\u3164\uffa0\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so category-C
# refusal missed them; explicit here, not via mixed-script heuristic.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))



# Mc viramas / musical stems render as nothing on a Latin/Cyrillic base
# yet are category Mc, so a virama suffix minted a twin namespace.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils

_PATH_COLON_TWINS = (
    IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
    | IDENTIFIER_PIPE_LOOKALIKES
    | IDENTIFIER_BACKSLASH_LOOKALIKES
)

# Uuid dedupe fold: every separator/dot/path/colon/pipe twin maps to
# the honest ASCII separator it renders as, so "a\u2010b" and "a-b"
# are one stored edge, not two relationships. Class split mirrors
# the central registry's grouping; an unlisted future registry member
# defaults to the dash class rather than slipping through unfolded.
_IDENTITY_FOLD = {ch: "-" for ch in IDENTIFIER_SEPARATOR_LOOKALIKES}
_IDENTITY_FOLD.update({ch: "_" for ch in
                       "\u02cd\u2017\u203f\u2054\ufe4d\ufe4e\ufe4f\uff3f"})
_IDENTITY_FOLD.update({ch: "'" for ch in
                       "\u2018\u2019\u02bc\u02b9\u2032\uff07\u201b\u2035"})
_IDENTITY_FOLD.update({ch: "," for ch in "\u201a\u201e"})
_IDENTITY_FOLD.update({ch: '"' for ch in "\u201c\u201d\u201f\u2033\u2036"})
# Triple primes render as three apostrophes, not one dash: the
# registry default above would fold "velan\u2034x" onto "velan-x"
# and break its convergence with honest "velan'''x" (which held
# only accidentally via NFKC before registration, probed 2026-12-16).
_IDENTITY_FOLD.update({ch: "'''" for ch in "\u2034\u2037"})
_IDENTITY_FOLD.update({ch: "." for ch in IDENTIFIER_DOT_LOOKALIKES})
_IDENTITY_FOLD.update({ch: ":" for ch in IDENTIFIER_COLON_LOOKALIKES})
_IDENTITY_FOLD.update({ch: "|" for ch in IDENTIFIER_PIPE_LOOKALIKES})
_IDENTITY_FOLD.update({ch: "\\" for ch in IDENTIFIER_BACKSLASH_LOOKALIKES})
for _ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES:
    if _ch in "\u2044\u2215\u2571\u29f6\u29f8\u2e4a":
        _IDENTITY_FOLD[_ch] = "/"
    elif _ch in "\u2572\u29f5\u29f7\u29f9":
        _IDENTITY_FOLD[_ch] = "\\"
    else:  # bracket/fence shapes, by side
        _name = unicodedata.name(_ch, "")
        _IDENTITY_FOLD[_ch] = "[" if ("LEFT" in _name or "TOP" in _name) else "]"
del _ch
# Basic Cyrillic homoglyphs: fold_seen_lookalikes deliberately keeps
# them (Russian prose must stay distinct in fingerprints), but in a
# uuid "аbc" is the Latin "abc" wearing a Cyrillic а. Local to dedupe.
_IDENTITY_FOLD.update({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0432": "b",
    "\u043a": "k", "\u043c": "m", "\u043d": "h", "\u0442": "t",
})


def _twin_key(value: str) -> str:
    """Visual-twin key: central identity skeleton + Nd/box folds.

    The central skeleton (core.access_gate._identity_key, the same
    registry context_builder/dedupe use) folds cross-script and
    rare-glyph homoglyphs plus same-script l/I/1 and O/0, applying
    the rare-glyph table BEFORE casefold (Armenian capital TI and
    Coptic capitals casefold to unlisted partners, palochka is not
    in the seen-text fold at all). This module previously folded
    only separator classes + basic Cyrillic after casefold, so
    "epO"/"ep0", "epl"/"ep1" and palochka spellings counted one
    stored edge as two relationships, and "personal"/"persona1"
    attested as two namespaces in one scope (probed 2026-12-16).
    Non-ASCII decimal digits fold to their ASCII value (mirroring
    core.identity) and box/block separator shapes fold onto the
    dash they render beside, so neither mints a twin scope.
    Twin detection only: stored ids stay verbatim, matching stays
    exact, a twin pair is refused/collapsed fail-closed.
    """
    key = _identity_key(value)
    return "".join(
        str(unicodedata.decimal(ch))
        if unicodedata.category(ch) == "Nd"
        else "-" if ch in MODEL_SEPARATOR_BOX_LOOKALIKES
        else ch
        for ch in key)


def _is_invisible(ch: str) -> bool:
    return (ch in _BLANK_GLYPHS
            or ch in _FORMAT_MN
            or ch in _MC_VIRAMAS
            or unicodedata.category(ch).startswith("C")
            or unicodedata.category(ch) in ("Zl", "Zp")
            or "\ufe00" <= ch <= "\ufe0f"
            or "\U000e0100" <= ch <= "\U000e01ef")


def _real_isinstance(value, types) -> bool:
    """isinstance by real type only, never consulting ``__class__``.

    A hostile ``__class__`` property raises (RuntimeError /
    KeyboardInterrupt / SystemExit carrying a secret) out of plain
    isinstance, and a spoofed ``__class__ = str/list/dict`` passes it
    only to crash the unbound base-class read with a raw TypeError.
    Honest subclasses still classify by their real type and are read
    through the base class below (2026-12-17 probe: 40/65 holes).
    """
    return issubclass(type(value), types)


def _plain_str(value, *, max_len=_MAX_RAW_CHARS):
    """Rebuild a str from stored characters, without subclass hooks.

    A str subclass can lie in __getitem__/strip/split (forged clean id,
    invented report lines, a 10M-char shell from a 1-char value); length
    and slicing go through the base class, oversized values are refused
    before any copy.
    """
    if not _real_isinstance(value, str):
        return None
    if str.__len__(value) > max_len:
        return None
    return str.__getitem__(value, slice(None))


def _clean_group_id(value):
    """One canonical namespace id, or None: never a look-alike partition."""
    plain = _plain_str(value, max_len=_MAX_GROUP_ID_CHARS)
    if plain is None:
        return None
    if plain != plain.strip() or not plain:
        return None
    # NFD/fullwidth twins must not mint a parallel namespace beside the
    # stored one; refuse rather than canonicalise onto another scope.
    if unicodedata.normalize("NFKC", plain) != plain:
        return None
    if any(_is_invisible(ch) or ch.isspace() for ch in plain):
        return None
    # Punctuation/currency-only ids ("///", "...", "$", "+") attest a
    # phantom namespace; a real id carries an L/N/So base ("$100" kept).
    if not any(
        ch not in _BLANK_GLYPHS
        and (unicodedata.category(ch)[0] in "LN"
             or unicodedata.category(ch) == "So")
        for ch in plain
    ):
        return None
    if is_mixed_script_identifier(plain):
        return None
    # Dash/underscore/apostrophe twins ("personal"+U+2010+"x") render as
    # the honest "-"/"_"/"'" namespace while partitioning separately;
    # refuse, never canonicalise onto the stored scope (2026-12-16).
    if any(ch in IDENTIFIER_SEPARATOR_LOOKALIKES for ch in plain):
        return None
    # Dot/middle-dot twins ("personal"+U+00B7+"x") do the same beside
    # honest "personal.x"; native-context dots (Catalan l·l, kana,
    # Armenian...) stay legal via the central predicate.
    if has_identifier_dot_lookalike(plain):
        return None
    # Slash/colon/backslash/pipe twins ("personal"+U+2215+"x",
    # U+2236, U+29F5) render as the honest "/"/":"/"\\" namespace
    # delimiter while partitioning separately; honest ASCII / : \ |
    # stay legal.
    if any(ch in _PATH_COLON_TWINS for ch in plain):
        return None
    return plain

try:
    from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF
    from graphiti_core.search.search_filters import (
        ComparisonOperator,
        DateFilter,
        SearchFilters,
    )
except ImportError:  # pragma: no cover - graphiti_core is a hard dependency live
    EDGE_HYBRID_SEARCH_RRF = None
    ComparisonOperator = DateFilter = SearchFilters = None


def _one_line(value, *, max_len: int = 200) -> str:
    """Inert single-line rendering: stored ids/types must not forge report lines."""
    plain = _plain_str(value)
    if plain is None or not plain.strip():
        return "?"
    cleaned = "".join(
        " " if _is_invisible(ch) else ch
        for ch in plain.strip())
    return " ".join(cleaned.split())[:max_len] or "?"


def _safe_attr(edge, name):
    try:
        return getattr(edge, name, None)
    except BaseException:  # noqa: BLE001 - sync read, no await point
        # A stored/foreign object's property must not crash the report
        # (or smuggle a forged line through its exception message,
        # incl. a forged KeyboardInterrupt/SystemExit carrying one).
        return None


_UNREADABLE = object()


def _currency_attr(edge, name):
    """Value of a currency field, or _UNREADABLE if it cannot be read.

    _safe_attr collapses "property raised" and "field is None" into None,
    which for invalid_at/expired_at/valid_at reads as "still current" —
    a raising property would hide an invalidation. Currency checks need
    the two apart and fail closed on unreadable. A missing field is also
    unreadable: currency cannot be proven for an edge that does not
    carry the field at all.
    """
    try:
        return getattr(edge, name)
    except BaseException:  # noqa: BLE001 - sync read, no await point
        return _UNREADABLE


def _edge_identity(edge):
    """Dedupe key for one stored edge, or None if identity is unprovable.

    The same edge returned repeatedly (driver retry, hybrid merge) must
    not inflate the reported relationship count. Key is the plain uuid,
    NFKC/casefold/invisible-folded so look-alike twins of one uuid count
    once; edges without a usable uuid are kept as-is (parallel facts
    between the same nodes are legitimate and must not collapse).
    """
    plain = _plain_str(_safe_attr(edge, "uuid"), max_len=_MAX_GROUP_ID_CHARS)
    if plain is None:
        return None
    # Fold every twin class, not only invisibles: separator/dot/
    # slash/colon twins (a-b vs a\u2010b, a.b vs a\u00b7b, a/b vs
    # a\u2215b), Cyrillic homoglyphs (abc vs \u0430bc) and enclosing/
    # combining marks (ab vs ab+U+20DD) each counted one stored edge
    # as two relationships. Mn/Me strip mirrors the retrieval-eval
    # query fingerprint; composed accents (café) survive NFKC as one
    # letter and stay distinct from the bare spelling.
    # Fold before NFKC too: U+2017 NFKC-decomposes to space+Mn, which
    # would erase the underscore twin before the fold could see it.
    prefolded = "".join(_IDENTITY_FOLD.get(ch, ch) for ch in plain.strip())
    # Central twin skeleton BEFORE NFKC/casefold (rare glyphs whose
    # casefold partner is unlisted, palochka, same-script l/I/1 and
    # O/0), then again after: NFKC can itself produce registry
    # glyphs, and the local Cyrillic fold above can produce o/l
    # spellings the same-script fold must still see.
    folded = "".join(
        _IDENTITY_FOLD.get(ch, ch)
        for ch in fold_seen_lookalikes(
            unicodedata.normalize("NFKC", _twin_key(prefolded)).strip())
        if not _is_invisible(ch)
        and unicodedata.category(ch) not in ("Mn", "Me"))
    return _twin_key(folded) or None


def format_edge(edge) -> str:
    return (f"  • {_one_line(_safe_attr(edge, 'source_node_uuid'))} "
            f"-{_one_line(_safe_attr(edge, 'relationship_type'), max_len=100)}-> "
            f"{_one_line(_safe_attr(edge, 'target_node_uuid'))}")


_MAX_EDGE_SNAPSHOT = 1000


class _EdgeSnapshot(list):
    """Bounded plain snapshot that signals its own truncation.

    A plain list cap was silent: 5000 edges became 1000 with no sign,
    and a group_id past position 1000 vanished from the scope while
    counts still attested the full set. ``truncated``/``total`` make
    the cap visible to every caller; list equality/len are unchanged.
    """

    __slots__ = ("total", "truncated")

    def __init__(self, items, total):
        super().__init__(items)
        self.total = total
        self.truncated = total > len(self)


def _edge_list(edges) -> _EdgeSnapshot:
    """Bounded plain snapshot: a list subclass must not invent edges."""
    if _real_isinstance(edges, list):
        return _EdgeSnapshot(
            list.__getitem__(edges, slice(0, _MAX_EDGE_SNAPSHOT)),
            list.__len__(edges))
    if _real_isinstance(edges, tuple):
        return _EdgeSnapshot(
            list(tuple.__getitem__(edges, slice(0, _MAX_EDGE_SNAPSHOT))),
            tuple.__len__(edges))
    return _EdgeSnapshot([], 0)


def _canonical_group_ids() -> list[str]:
    """The four canonical namespaces, from config (never an unscoped search).

    An unscoped ``graphiti.search`` walks every group in the graph, so a
    diagnostic demo would print edges from namespaces it was never asked
    about. Resolve the same ids ingest writes to, de-duplicated in order.
    """
    memory = get_config().memory
    ids = []
    seen_keys = set()
    for raw in (memory.personal_group_id, memory.project_group_id,
                memory.knowledge_group_id, memory.experience_group_id):
        clean = _clean_group_id(raw)
        if clean is None:
            # Fail closed as a whole (as context_builder does): silently
            # dropping one dirty id narrowed the scope while the report
            # still printed counts as if all four namespaces were read.
            raise ValueError("invalid canonical group id configured")
        # Twin namespaces ("personal" beside "persona1", a pure
        # Coptic respelling, an Nd-digit spelling) are duplicates
        # wearing another glyph: exact-match dedupe attested both
        # partitions as separate scopes in one search.
        key = _twin_key(clean)
        if key in seen_keys:
            raise ValueError("duplicate canonical group id configured")
        seen_keys.add(key)
        ids.append(clean)
    return ids


def _current_filter():
    """Only currently-valid edges: invalidated facts are not current facts."""
    if SearchFilters is None:
        return None
    return SearchFilters(
        invalid_at=[[DateFilter(date=None,
                                 comparison_operator=ComparisonOperator.is_null)]]
    )


def _flag_blocks(value) -> bool:
    """Deleted/quarantine flag semantics, mirroring context_builder.

    Only a clearly-false flag means visible; a corrupt truthy value
    (1, "evt-1", a lying subclass) is not proof of visibility.
    """
    if value is None or value is False:
        return False
    if type(value) is bool:
        return True
    if type(value) in (int, float):
        return value != 0
    if type(value) is str:
        return value.strip().lower() not in {"", "false", "0", "no"}
    return True


def _quarantine_blocks(value) -> bool:
    if value is None or value is False:
        return False
    if type(value) in (list, tuple, set, frozenset, dict, str, bytes):
        return len(value) > 0
    if type(value) in (int, float):
        return value != 0
    return True


def _edge_flag(edge, name):
    """Flag value, _UNREADABLE if present-but-raising, None if absent.

    Graphiti edge objects carry extra stored properties in the
    ``attributes`` dict, so a deleted/quarantine mark stored on the
    relationship is read from there when there is no direct attribute.
    """
    value = _currency_attr(edge, name)
    if value is _UNREADABLE and _has_attr_slot(edge, name):
        return _UNREADABLE
    attributes = _currency_attr(edge, "attributes")
    if attributes is _UNREADABLE:
        if _has_attr_slot(edge, "attributes"):
            return _UNREADABLE
        return None if value is _UNREADABLE else value
    if attributes is not None and not _real_isinstance(attributes, dict):
        # Present-but-unreadable stored properties ([("deleted",True)],
        # "deleted", 1, a custom mapping) were silently ignored and
        # the edge kept as current; a deleted mark we cannot read is
        # not proof of visibility. attributes=None is the legitimate
        # "no stored properties" spelling and stays readable.
        return _UNREADABLE
    if _real_isinstance(attributes, dict) and dict.__contains__(attributes, name):
        stored = dict.get(attributes, name)
        if value is _UNREADABLE:
            return stored
        # Direct attribute and stored property disagree (deleted=None
        # over attributes.deleted=True): unreadable, hence blocked.
        try:
            agree = value is stored or (type(value) is type(stored)
                                        and value == stored)
        except BaseException:  # noqa: BLE001 - hostile __eq__, fail closed
            agree = False
        return value if agree else _UNREADABLE
    return None if value is _UNREADABLE else value


def _edge_blocked(edge) -> bool:
    for flag in ("deleted", "erasure_quarantined"):
        value = _edge_flag(edge, flag)
        if value is _UNREADABLE or _flag_blocks(value):
            return True
    value = _edge_flag(edge, "erasure_quarantine")
    return value is _UNREADABLE or _quarantine_blocks(value)


def _current_edges(edges, group_ids) -> list:
    """Post-filter defence: drop foreign-group / invalidated / expired edges
    even if a driver ignored group_ids or the temporal filter."""
    # Exact plain container of exact plain ids: a bare string would
    # split into one-letter scopes, an EqStr group_id with a forged
    # __hash__/__eq__ would walk into a foreign namespace.
    if type(group_ids) not in (list, tuple):
        return []
    group_snapshot = _edge_list(group_ids)
    if group_snapshot.truncated:
        # A scope id past the cap (personal at position 1001) dropped
        # silently while the report attested the full scope: refuse
        # the truncated input instead of narrowing it quietly.
        raise ValueError(
            f"group_ids truncated at {_MAX_EDGE_SNAPSHOT} of "
            f"{group_snapshot.total}; refusing partial scope")
    allowed = set()
    seen_keys = {}
    for raw in group_snapshot:
        clean = _clean_group_id(raw)
        if clean is None:
            continue
        # Two distinct spellings of one visual namespace in a single
        # scope ("personal" + "persona1") must not both attest:
        # refuse the ambiguous scope instead of printing edges from
        # a twin partition as if it were a second namespace. An
        # exact repeat of one id is the same scope, still legal.
        key = _twin_key(clean)
        if key in seen_keys and seen_keys[key] != clean:
            raise ValueError(
                "twin group ids in one scope; refusing ambiguous scope")
        seen_keys[key] = clean
        allowed.add(clean)
    if not allowed:
        return []
    edge_snapshot = _edge_list(edges)
    if edge_snapshot.truncated:
        raise ValueError(
            f"edges truncated at {_MAX_EDGE_SNAPSHOT} of "
            f"{edge_snapshot.total}; refusing partial result")
    now = datetime.now(timezone.utc)
    kept = []
    seen_identities = set()
    for edge in edge_snapshot:
        group = _clean_group_id(_safe_attr(edge, "group_id"))
        if group is None or group not in allowed:
            continue
        # Soft-deleted / erasure-quarantined edges are not current
        # facts, exactly as in context_builder. The flags are optional
        # on a Graphiti edge object (they may live in ``attributes``),
        # so a genuinely absent flag means "not marked", while a
        # present-but-raising flag fails closed.
        if _edge_blocked(edge):
            continue
        # Unreadable/missing currency fields fail closed: an edge whose
        # invalidation cannot be read is not presented as a current fact.
        if _currency_attr(edge, "invalid_at") is not None:
            continue
        if _currency_attr(edge, "expired_at") is not None:
            continue
        valid_at = _currency_attr(edge, "valid_at")
        if valid_at is _UNREADABLE:
            # valid_at is the one optional field (older edges lack it and
            # mean "valid since stored"); a present-but-raising valid_at
            # is indistinguishable from missing here, so distinguish by
            # presence in the instance dict / class before trusting None.
            if _has_attr_slot(edge, "valid_at"):
                continue
            valid_at = None
        if not _already_valid(valid_at, now):
            continue
        identity = _edge_identity(edge)
        if identity is not None:
            if identity in seen_identities:
                continue
            seen_identities.add(identity)
        kept.append(edge)
    return kept


def _has_attr_slot(edge, name) -> bool:
    """True if `name` exists on the object without invoking its getter."""
    try:
        if name in vars(edge):
            return True
    except BaseException:  # noqa: BLE001 - hostile __dict__, sync read
        pass
    for klass in type(edge).__mro__:
        if name in vars(klass):
            return True
    return False


def _parse_moment(value):
    """Trusted aware datetime for a stored timestamp, or None.

    Unparseable values and foreign tzinfo subclasses (which decide
    utcoffset() themselves and can shift a future wall time into the
    past, raise, or hang the post-filter) are unprovable: None.
    """
    if type(value) is datetime:
        moment = value
    elif _real_isinstance(value, str):
        plain = _plain_str(value, max_len=64)
        if plain is None:
            return None
        # Central contract, not bare fromisoformat: twin spellings
        # ("+00:60" carried an hour, arbitrary separator, overprecise
        # fraction, week without weekday, "-00:00" unknown offset)
        # attested a moment here while normalize_dt refused the same
        # stored string (2026-12-17 probe). Naive still means UTC.
        from core.datetime_utils import normalize_dt

        moment = normalize_dt(plain)
        if moment is None:
            return None
    else:
        return None
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    if type(moment.tzinfo) not in (timezone, ZoneInfo):
        return None
    return moment


def _already_valid(valid_at, now) -> bool:
    """A fact that only becomes valid in the future is not a current fact.

    Unparseable non-empty valid_at fails closed: currency cannot be
    proven, so the edge is not presented as current.
    """
    if valid_at is None:
        return True
    moment = _parse_moment(valid_at)
    if moment is None:
        return False
    try:
        return moment <= now
    except BaseException:  # noqa: BLE001 - hostile tzinfo/compare
        return False


def _plain_now(now):
    if now is None:
        return datetime.now(timezone.utc)
    if type(now) is not datetime or (
            now.tzinfo is not None
            and type(now.tzinfo) not in (timezone, ZoneInfo)):
        raise TypeError("now must be a plain datetime with a trusted tzinfo")
    return now


def _recent_edges(edges, group_ids, *, now=None, hours: int = 24) -> list:
    """Current edges provably inside the last ``hours`` window.

    The "Recent Context (Last 24h)" strategy used to print any current
    edge as recent -- a fact valid since 2020 counted. Recency must be
    proven by a parseable valid_at (falling back to created_at only
    when valid_at is absent/None) inside [now-hours, now]; an edge
    with no provable timestamp is not recent.
    """
    # hours=True silently meant 1 hour; nan/inf/10**9/"24" leaked raw
    # timedelta errors. Validate first, with a clean named error.
    if type(hours) not in (int, float):
        raise TypeError("hours must be a number")
    if not math.isfinite(hours) or not 0 < hours <= 24 * 366 * 100:
        raise ValueError("hours must be finite and within (0, 878400]")
    now = _plain_now(now)
    cutoff = now - timedelta(hours=hours)
    recent = []
    for edge in _current_edges(edges, group_ids):
        stamp = _currency_attr(edge, "valid_at")
        if stamp is _UNREADABLE or stamp is None:
            stamp = _currency_attr(edge, "created_at")
        if stamp is _UNREADABLE or stamp is None:
            continue
        moment = _parse_moment(stamp)
        if moment is None:
            continue
        try:
            if cutoff <= moment <= now:
                recent.append(edge)
        except BaseException:  # noqa: BLE001 - hostile tzinfo/compare
            continue
    return recent


def _recent_filter(now=None):
    """Search-side 24h window on valid_at, plus invalid_at IS NULL."""
    if SearchFilters is None:
        return None
    now = _plain_now(now)
    return SearchFilters(
        valid_at=[[DateFilter(
            date=now - timedelta(hours=24),
            comparison_operator=ComparisonOperator.greater_than_equal)]],
        invalid_at=[[DateFilter(date=None,
                                 comparison_operator=ComparisonOperator.is_null)]],
    )


async def _bounded(coro):
    """Bounded driver call: builtin TimeoutError only on real budget
    expiry. bounded_await, not wait_for (2026-12-16 probe): a driver
    swallowing CancelledError attested forged/late search results, a
    driver-raised TimeoutError masqueraded as budget expiry, and a
    self-cancel masqueraded as outer cancellation."""
    try:
        return await bounded_await(coro, _SEARCH_TIMEOUT_SECONDS)
    except TimeoutError as exc:
        raise TimeoutError("search strategy exceeded its time budget") from exc


async def test_search_strategies():
    graphiti_client = get_graphiti_client()
    # Bounded wait: a hung driver must not hang the diagnostic forever
    # (fast answer first; background verification gets its own budget).
    graphiti = await _bounded(graphiti_client.ensure_ready())
    group_ids = _canonical_group_ids()
    current = _current_filter()

    print("🔍 STRATEGY 1: Keyword Search")
    edges = _current_edges(
        await _bounded(graphiti.search("Neo4j database", group_ids=group_ids,
                            num_results=5, search_filter=current)),
        group_ids)
    print(f"Found {len(edges)} relationships:")
    for edge in edges:
        print(format_edge(edge))

    print("\n🔍 STRATEGY 2: Hybrid Search")
    # graphiti.search() has no search_recipe parameter (passing one raised
    # TypeError live, and the old recipe was a *node* recipe anyway); the
    # hybrid edge recipe belongs to search_(), whose result carries .edges.
    if EDGE_HYBRID_SEARCH_RRF is not None:
        results = await _bounded(graphiti.search_(
                "What is the main technology in Fractal Memory?",
                config=EDGE_HYBRID_SEARCH_RRF, group_ids=group_ids,
                search_filter=current))
        edges = _current_edges(_safe_attr(results, "edges"), group_ids)[:10]
    else:
        edges = _current_edges(
            await _bounded(graphiti.search(
                    "What is the main technology in Fractal Memory?",
                    group_ids=group_ids, num_results=10,
                    search_filter=current)),
            group_ids)
    print(f"Found {len(edges)} relationships:")
    for edge in edges:
        print(format_edge(edge))

    print("\n🔍 STRATEGY 3: Relationship Search")
    edges = _current_edges(
        await _bounded(graphiti.search("Who works on the project?",
                            group_ids=group_ids, num_results=10,
                            search_filter=current)),
        group_ids)
    print(f"Found {len(edges)} relationships:")
    for edge in edges:
        print(format_edge(edge))

    print("\n🔍 STRATEGY 4: Recent Context (Last 24h)")
    recent_edges = _recent_edges(
        await _bounded(graphiti.search("Recent activity", group_ids=group_ids,
                            num_results=5, search_filter=_recent_filter())),
        group_ids)
    print(f"Recent relationships: {len(recent_edges)}")


if __name__ == "__main__":
    try:
        asyncio.run(test_search_strategies())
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

