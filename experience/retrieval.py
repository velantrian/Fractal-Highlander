from __future__ import annotations

import math
import unicodedata
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from itertools import islice

from core.access_gate import _identity_key
from core.config import get_config
from core.driver_bounds import bounded_await
from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_DOT_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
    MC_VIRAMA_GLYPHS,
)


SUCCESS_PATTERN_PAGE_SIZE = 50
_MAX_PAGES = 200
_MAX_FILTER_CHARS = 500
_MAX_SCAN_ITEMS = 10_000
_QUERY_TIMEOUT_SECONDS = 180

# Blank glyphs render as nothing but are not Cf (braille blank, Hangul
# fillers, object replacement); with private-use Co and noncharacters Cn
# they minted invisible twins on the read side ("shell\u2800" evaded a
# forbidden "shell") although the writer (experience.models) refuses them.
# Egyptian full/half blank (U+13441/U+13442, Lo) and musical null
# notehead (U+1D159, So) included: "shell"+blank evaded a forbidden
# "shell" on the read side although the writer refuses it.
_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so the Cc/Cf
# refusal missed them; twins were refused only incidentally by the
# mixed-script check, which is a heuristic, not this guarantee.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc viramas / musical stems render as nothing alone: «method»+U+A9C0
# minted a twin filter/tool the writer side already refuses.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils
_INVISIBLE_CATEGORIES = {"Cc", "Cf", "Cs", "Zl", "Zp", "Cn", "Co"}

# Whole central twin registries, as the closed modules apply them:
# _clean_tool_name once had none, so "shell\u2010x" evaded a forbidden
# "shell-x" and "shell\u00b7" evaded "shell"; row keys carried the
# same twins beside honest keys. Honest ASCII delimiters stay legal.
_LABEL_TWINS = (
    IDENTIFIER_SEPARATOR_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
    | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
    | IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | MODEL_SEPARATOR_BOX_LOOKALIKES
    | _MC_VIRAMAS
)


def _has_twin(text: str) -> bool:
    # Edge dot twins too: the central predicate's Catalan exception
    # waves "shell\u00b7" through (empty neighbour), yet it renders
    # as the forbidden "shell" with a dot.
    return (any(ch in _LABEL_TWINS for ch in text)
            or (text and (text[0] in IDENTIFIER_DOT_LOOKALIKES
                          or text[-1] in IDENTIFIER_DOT_LOOKALIKES))
            or has_identifier_dot_lookalike(text)
            or has_non_ascii_decimal_digit(text))


def _is_invisible(ch: str) -> bool:
    return (ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS or ch in _FORMAT_MN
            or unicodedata.category(ch) in _INVISIBLE_CATEGORIES)


def _skeleton_key(text: str) -> str:
    """Visual-twin identity for dedupe/conflict checks only.

    Central skeleton (core.access_gate._identity_key, same registry as
    context_builder/search_strategies/dedupe): cross-script homoglyphs
    plus same-script l/I/1 and O/0. Exact/casefold keys here let twin
    run_ids ("ep1"/"epl") fill the limit as distinct runs, a forged
    "app1icability" receipt ride through, and "too1s" sit beside the
    honest "tools" key (2026-12-16 probe, HOLES=17+3). Stored values
    stay verbatim and positive matching stays exact; folding only
    refuses/dedupes/strips, so it can only fail closed. S/5, Z/2, B/8
    and rn/m stay distinct.
    """
    # Skeleton before and after NFKC: NFKC can produce a twin spelling
    # (fullwidth) and a rare glyph can casefold into one.
    return _identity_key(unicodedata.normalize("NFKC", _identity_key(text)))


def _has_visible_base(text: str) -> bool:
    # Blank glyphs carry visible categories (U+2800 is So, U+3164 is Lo),
    # so category alone would attest them as a visible base. Letter/
    # digit/other-symbol only: bare «$»/«€»/«+» (Sc/Sm) attested a
    # phantom tool/filter no reader can name (writer rule, models.py).
    return any(
        not _is_invisible(ch)
        and (unicodedata.category(ch)[0] in "LN"
             or unicodedata.category(ch) == "So")
        for ch in text
    )


def _is_real(value, cls) -> bool:
    # isinstance consults the instance's __class__ attribute, so a
    # hostile property raising KeyboardInterrupt/SystemExit/custom
    # BaseException (secret in the message) escaped verbatim through
    # every classification here -- tool constraints, recorded tools,
    # patterns, driver rows and page containers (probed 2026-12-17:
    # 113/192 holes) -- and a __class__=str/list/dict spoof passed
    # classification then crashed base-class reads with a raw
    # descriptor TypeError. Classify by real type (mirror of
    # core.text_utils._is_real); honest subclasses still pass and
    # are read through the base class. ABCs (Iterable/Mapping) keep
    # working: issubclass consults the real class, never the instance.
    return issubclass(type(value), cls)


def _plain_bounded(value, cap: int) -> str | None:
    """Plain copy of a string's real content, or None when over `cap`.

    A str subclass can lie through strip()/casefold()/__len__/__iter__:
    a recorded "shell" whose strip() answers "git" evaded the forbidden
    check, and a __len__ lie smuggled a 300k goal past the row bound.
    Slicing through the base class copies the stored characters (at most
    cap+1 of them) and drops every overridden method.
    """
    if not _is_real(value, str):
        return None
    plain = str.__getitem__(value, slice(0, cap + 1))
    return plain if len(plain) <= cap else None


def _base_iter(values):
    """Iterate a builtin container's stored items, not a subclass story.

    list/tuple/set/frozenset subclasses can invent items through
    __iter__ (an EvilList of ["shell"] presented as ["git"]); base-class
    iteration reads what is actually stored. Other iterables (one-shot
    generators supplied by the caller) pass through unchanged.
    """
    for cls in (list, tuple, set, frozenset):
        if _is_real(values, cls):
            return cls.__iter__(values)
    return iter(values)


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
    plain = _plain_bounded(value, 200)
    if plain is None or any(_is_invisible(c) for c in plain):
        return None
    cleaned = plain.strip()
    if not cleaned:
        return ""
    if not _has_visible_base(cleaned):
        return None  # punctuation/combining-only: no tool identity
    if any(c.isspace() for c in cleaned) or _has_twin(cleaned) \
            or is_mixed_script_identifier(cleaned):
        return None
    # NFC both sides: an NFD recorded "cafe\u0301" otherwise mints a twin
    # of NFC "café" that evades an exact forbidden/available match.
    return unicodedata.normalize(
        "NFC", unicodedata.normalize("NFC", cleaned).casefold()
    )


def _normalized_names(values: Iterable[str] | None) -> set[str] | None:
    """Normalize a tool-name constraint strictly.

    A garbage constraint (int, dict, list with non-strings) must raise, never
    silently coerce: coercing ``[None, True, 123]`` to {"none", "true", "123"}
    once let a pattern look applicable against tools nobody declared.
    """
    if values is None:
        return None
    if _is_real(values, str):
        values = [values]
    if _is_real(values, (dict, bytes)) or not _is_real(values, Iterable):
        raise TypeError("tool names must be a string or an iterable of strings")
    names: set[str] = set()
    scanned = 0
    try:
        iterator = _base_iter(values)
    except BaseException:  # noqa: BLE001 - hostile constraint iterator
        raise TypeError(
            "tool names must be a string or an iterable of strings") from None
    while True:
        try:
            value = next(iterator)
        except StopIteration:
            break
        except BaseException:  # noqa: BLE001 - forged BaseException/secret
            raise TypeError(
                "tool names must be a string or an iterable of strings"
            ) from None
        scanned += 1
        if scanned > _MAX_SCAN_ITEMS:
            # Empty/duplicate names never grow `names`; without a scan cap
            # an endless iterable hangs the caller forever.
            raise ValueError("too many tool names")
        if len(names) >= 1000:
            raise ValueError("too many tool names")
        if not _is_real(value, str):
            raise TypeError("tool names must be clean short strings")
        cleaned = _clean_tool_name(value)
        if cleaned is None:
            raise TypeError("tool names must be clean short strings")
        if cleaned:
            names.add(cleaned)
    return names


def _bounded_limit(limit: int) -> int:
    # Exact plain int: an int subclass can lie through comparisons and
    # reach the driver as a different limit than the one validated.
    if type(limit) is not int:
        raise TypeError("limit must be an int")
    return max(1, min(limit, 50))


def _filter_text(value: str | None, field: str) -> str | None:
    if value is None:
        return None
    if not _is_real(value, str):
        raise TypeError(f"{field} must be a string or None")
    # Validate and return the plain stored text: a subclass __iter__/
    # __len__ lie once hid a zero-width char from this scan while the
    # driver received the real, dirty string.
    plain = _plain_bounded(value, _MAX_FILTER_CHARS)
    if plain is None or any(_is_invisible(c) for c in plain):
        raise ValueError(f"{field} is too long or contains format/control chars")
    if plain.strip() and not _has_visible_base(plain):
        raise ValueError(f"{field} is too long or contains format/control chars")
    return plain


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
        # Base-class read: a dict subclass get() once invented ["git"]
        # over a stored ["shell"], attesting the pattern applicable.
        raw = dict.get(pattern, field)
        if raw is None:
            continue
        if _is_real(raw, str):
            raw = [raw]
        if _is_real(raw, (dict, bytes)) or not _is_real(raw, Iterable):
            # Corrupt recorded provenance: unknown, so constrained reuse
            # fails closed instead of crashing or inventing tool names.
            return set(), False
        scanned = 0
        try:
            iterator = _base_iter(raw)
        except BaseException:  # noqa: BLE001 - corrupt recorded provenance
            return set(), False
        while True:
            try:
                value = next(iterator)
            except StopIteration:
                break
            except BaseException:  # noqa: BLE001 - forged BaseException
                return set(), False  # unknown provenance, fail closed
            scanned += 1
            if scanned > _MAX_SCAN_ITEMS:
                return set(), False  # unbounded provenance: unknown
            if value is None:
                continue  # collect() over an OPTIONAL MATCH may yield nulls
            if not _is_real(value, str):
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
    if not _is_real(pattern, dict):
        raise TypeError("pattern must be a dict")
    required, tool_requirement_known = _recorded_required_tools(pattern)
    missing = (
        sorted(required - available)
        if tool_requirement_known and available is not None
        else []
    )
    # Forbidden matching is skeleton-aware: a recorded "she11"/"g1t"
    # evaded forbidden "shell"/"git" under exact matching, and a
    # forbidden twin spelling must block the honest recorded tool too.
    # Available matching above stays exact, so a twin spelling never
    # attests a tool as available (fail-closed both ways).
    forbidden_keys = {_skeleton_key(name) for name in forbidden}
    blocked = (
        sorted(name for name in required
               if _skeleton_key(name) in forbidden_keys)
        if tool_requirement_known else []
    )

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


def _strip_receipt(row: dict) -> None:
    """Drop any stored applicability receipt, including twin keys.

    A receipt is minted only by the constrained check; a stored/forged
    one must never ride through as proof — nor a case/NFD/fullwidth
    twin key ("Applicability") that a case-insensitive reader would
    pick up as the receipt this check never issued.
    """
    for key in list(row):
        plain = _plain_bounded(key, 128)
        # Keep letters/digits only: separator/wrap/space twins
        # ("applicability:", "[applicability]", "appli cability") are
        # the same forged receipt to a lenient reader.
        if plain is not None and _skeleton_key("".join(
            ch
            for ch in unicodedata.normalize("NFKC", plain.strip()).casefold()
            if unicodedata.category(ch)[0] in "LN" and not _is_invisible(ch)
        )) == _skeleton_key("applicability"):
            try:
                del row[key]
            except BaseException:  # noqa: BLE001 - hostile key hash
                # A str-subclass key whose __hash__ raises a forged
                # BaseException must not leak it, and the forged
                # receipt must not ride through undeleted.
                raise TypeError(
                    "pattern keys must be clean plain strings") from None


def _filter(
    patterns: Iterable[dict],
    available: set[str] | None,
    forbidden: set[str],
    constrained: bool,
) -> list[dict]:
    if _is_real(patterns, (str, bytes, dict)) or not _is_real(patterns, Iterable):
        raise TypeError("patterns must be an iterable of dicts")
    rows: list[dict] = []
    scanned = 0
    try:
        iterator = _base_iter(patterns)
    except BaseException:  # noqa: BLE001 - hostile patterns iterator
        raise TypeError("patterns must be an iterable of dicts") from None
    while True:
        try:
            raw = next(iterator)
        except StopIteration:
            break
        except BaseException:  # noqa: BLE001 - forged BaseException/secret
            raise TypeError("patterns must be an iterable of dicts") from None
        scanned += 1
        if scanned > _MAX_SCAN_ITEMS:
            raise ValueError("too many patterns")

        if not _is_real(raw, dict):
            raise TypeError("patterns must be an iterable of dicts")
        # Plain copy of stored pairs; dict(raw) trusts subclass keys()/
        # __getitem__ stories about what the pattern contains.
        row = dict(dict.items(raw))
        # Twin/duplicate keys ("tools" beside "tools‐x"/"ｔools") are
        # ambiguous provenance: the check reads the honest key while
        # a lenient downstream reader may pick the twin. Refuse.
        seen_keys = set()
        for key in list(row):
            plain_key = _plain_bounded(key, 128)
            if plain_key is None or not plain_key \
                    or plain_key != plain_key.strip() \
                    or unicodedata.normalize("NFKC", plain_key) != plain_key \
                    or _has_twin(plain_key) \
                    or any(_is_invisible(c) for c in plain_key):
                raise TypeError(
                    "pattern keys must be clean plain strings")
            folded_key = _skeleton_key(plain_key)
            if folded_key in seen_keys:
                raise TypeError("pattern keys must not repeat as twins")
            seen_keys.add(folded_key)
        _strip_receipt(row)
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


def _bounded_row_inner(record) -> dict | None:
    """Copy one driver row within writer-shaped bounds, or drop it.

    A corrupt/legacy row carrying a multi-megabyte goal or a 100k tool
    list must not blow up the caller's context; truncating silently
    would misstate the record, so an over-bound row is dropped whole.
    """
    if _is_real(record, dict):
        # Base-class items: a dict subclass items() once invented an
        # innocent tools list over the stored forbidden one.
        items = dict.items(record)
    elif _is_real(record, Mapping):
        items = record.items()
    else:
        # Pairs sequence: keep it as pairs so duplicate keys are seen
        # instead of silently overwriting (a second "tools" entry once
        # replaced the recorded ["shell"] with ["git"]).
        items = _base_iter(record)
    row: dict = {}
    seen_keys: set[str] = set()
    for key, value in islice(items, _MAX_ROW_KEYS + 1):
        if len(row) >= _MAX_ROW_KEYS:
            return None
        plain_key = _plain_bounded(key, 128)
        if (
            plain_key is None
            or not plain_key
            or plain_key != plain_key.strip()
            or unicodedata.normalize("NFC", plain_key) != plain_key
            # NFKC/fullwidth and separator/dot/colon/pipe/box/digit
            # twin keys ("ｌｉｋｅ", "tools‐x") beside honest keys are
            # ambiguous provenance a lenient reader folds onto the
            # honest field; the whole row drops, never a guess.
            or unicodedata.normalize("NFKC", plain_key) != plain_key
            or _has_twin(plain_key)
            or any(
                _is_invisible(c)
                or unicodedata.category(c) == "Me"
                or "\ufe00" <= c <= "\ufe0f"
                or "\U000e0100" <= c <= "\U000e01ef"
                for c in plain_key
            )
        ):
            return None
        # Duplicate or case-twin keys ("tools"/"Tools") are ambiguous
        # provenance: which value a reader picks must not decide safety.
        folded_key = _skeleton_key(plain_key)
        if folded_key in seen_keys:
            return None
        seen_keys.add(folded_key)
        value = _bounded_value(value)
        if value is _DROP:
            return None
        row[plain_key] = value
    return row


def _bounded_row(record) -> dict | None:
    try:
        return _bounded_row_inner(record)
    except BaseException:  # noqa: BLE001 - corrupt driver row, drop whole
        # A Mapping/pairs read raising KeyboardInterrupt/SystemExit/
        # custom BaseException escaped verbatim with its secret on
        # direct calls (_clean_records already skipped such rows).
        # Sync read, no await point: forged means corrupt, drop it.
        return None


_DROP = object()


def _bounded_value(value):
    """Writer-shaped scalar/list copy, or _DROP for corrupt values.

    Subclass __len__ lies once smuggled a 5000-item tool list and a
    300k goal past the bounds; nested dicts and 100k-digit ints rode
    through unbounded; a NaN quality_score attested as a real score.
    """
    if value is None or type(value) is bool:
        return value
    if _is_real(value, str):
        plain = _plain_bounded(value, _MAX_ROW_TEXT)
        if plain is None:
            return _DROP
        if plain.strip() and not _has_visible_base(plain):
            return ""  # invisible/phantom-only text attests no content
        return plain
    if _is_real(value, (list, tuple)):
        items = []
        for item in islice(_base_iter(value), _MAX_ROW_LIST + 1):
            if len(items) >= _MAX_ROW_LIST:
                return _DROP
            if _is_real(item, str):
                plain = _plain_bounded(item, _MAX_ROW_ITEM_TEXT)
                if plain is None:
                    return _DROP
                if plain.strip() and not _has_visible_base(plain):
                    plain = ""
                items.append(plain)
            elif item is None or type(item) is bool:
                items.append(item)
            elif type(item) is int and item.bit_length() <= 63:
                items.append(item)
            elif type(item) is float and math.isfinite(item):
                items.append(item)
            else:
                return _DROP
        return items
    if type(value) is int:
        return value if value.bit_length() <= 63 else _DROP
    if type(value) is float:
        return value if math.isfinite(value) else _DROP
    if _is_real(value, datetime):
        # Exact rebuild from base-class fields: a datetime subclass
        # with a lying isoformat() once rode into the result and
        # forged its own timestamp downstream.
        return datetime(
            datetime.year.__get__(value), datetime.month.__get__(value),
            datetime.day.__get__(value), datetime.hour.__get__(value),
            datetime.minute.__get__(value),
            datetime.second.__get__(value),
            datetime.microsecond.__get__(value),
            tzinfo=datetime.tzinfo.__get__(value),
            fold=datetime.fold.__get__(value))
    if _is_real(value, date):
        return date(date.year.__get__(value), date.month.__get__(value),
                    date.day.__get__(value))
    return _DROP


def _clean_records(records, max_scan: int) -> list[dict]:
    rows = []
    # Cap records examined, not only rows kept: an endless stream of
    # malformed records never grows `rows` and used to hang forever.
    for record in islice(records, max_scan):
        try:
            row = _bounded_row(record)
        except BaseException:  # noqa: BLE001 - malformed driver row, skip it
            # A row whose Mapping/pairs read raises KeyboardInterrupt/
            # SystemExit/custom BaseException escaped verbatim with its
            # secret: only Exception was caught. Sync scan, no await
            # point, so a forged BaseException is just a corrupt row.
            continue
        if row is not None:
            rows.append(row)
    return rows


def _rows(result) -> list[dict]:
    try:
        # A provider records property / iterator can raise a forged
        # BaseException verbatim with its secret; sync read, no await
        # point, so it is just a malformed result: no rows attested.
        records = getattr(result, "records", None)
        if _is_real(records, (str, bytes, dict)) or records is None:
            return []
        return _clean_records(_base_iter(records), _MAX_SCAN_ITEMS)
    except BaseException:  # noqa: BLE001 - malformed provider result
        return []


def _raw_page_fingerprint(raw_page: list) -> tuple[str, ...]:
    """Identity tokens of raw records, before cleaning drops any.

    A driver ignoring SKIP returns the same page forever; cleaned rows
    cannot prove that when every row is malformed (they all vanish), so
    pagination compares raw run_id/uuid tokens and stops on a repeat
    instead of burning _MAX_PAGES round-trips. Identity-less records
    share a positional token: consecutive such pages are indistinguishable
    from a stuck driver and stop, matching the cleaned-row guard.
    """
    tokens = []
    for index, record in enumerate(raw_page):
        token = None
        if _is_real(record, dict):
            for key in ("run_id", "uuid"):
                token = _plain_bounded(dict.get(record, key), 512)
                if token:
                    break
        # Skeleton token: a stuck driver respelling the same page with
        # twin run_ids ("ep1" then "epl") is still the same page.
        tokens.append(
            _skeleton_key("".join(
                ch for ch in token.strip() if not _is_invisible(ch)))
            if token else f"#{index}")
    return tuple(tokens)


def _run_id_key(row) -> str | None:
    run_id = dict.get(row, "run_id") if _is_real(row, dict) else None
    plain = _plain_bounded(run_id, 512)
    if plain is None or not plain.strip():
        return None
    # Writer refuses mixed-script / spaced identifiers; a homoglyph twin
    # run_id is a corrupt identity, not a second distinct run. Invisible
    # glyphs fold away first (U+3164 is Lo and would fake a script mix).
    visible = "".join(ch for ch in plain.strip() if not _is_invisible(ch))
    if any(c.isspace() for c in visible) or is_mixed_script_identifier(visible):
        return None
    # Padded / case / invisible / NFD variants are one identity, not
    # fresh rows filling the caller's limit with duplicates.
    folded = _skeleton_key("".join(
        ch
        for ch in unicodedata.normalize("NFC", plain.strip()).casefold()
        if not _is_invisible(ch)
    ))
    return folded if folded and _has_visible_base(folded) else None


async def _execute(graphiti, query: str, **params):
    # A hung driver must not hang the caller forever; same bound the
    # other graph readers use. Timeout propagates honestly, never as
    # an empty result that would attest "no experience recorded".
    # bounded_await, not wait_for (2026-12-16 probe): a driver
    # swallowing CancelledError attested FORGED rows after the
    # budget, a swallowing loop held the caller 5x past it, and a
    # driver-raised TimeoutError leaked its raw message masquerading
    # as budget expiry. Only a real expiry is TimeoutError here; the
    # abandoned reply is discarded, never attested.
    return await bounded_await(
        graphiti.driver.execute_query(query, **params),
        _QUERY_TIMEOUT_SECONDS,
    )


async def _read_success_pattern_page(
    graphiti,
    *,
    task_type: str | None,
    context_hash: str | None,
    offset: int,
    page_size: int,
) -> tuple[list[dict], int, tuple[str, ...]]:
    bounded_size = _bounded_limit(page_size)
    result = await _execute(
        graphiti,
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
        offset=max(0, offset) if type(offset) is int else 0,
        limit=max(1, min(bounded_size, SUCCESS_PATTERN_PAGE_SIZE)),
    )
    # An over-returning driver must not inflate the page: offset math
    # and the caller's limit both assume at most page_size rows. Return
    # the raw count too: pagination must advance by records the driver
    # actually returned, not by rows surviving cleaning, or one corrupt
    # row in a full page silently hides every later valid pattern.
    try:
        # Same forged-BaseException provider surface as _rows: a
        # records property/iterator raising KeyboardInterrupt with a
        # secret must not escape; malformed page, nothing attested.
        records = getattr(result, "records", None)
        if _is_real(records, (str, bytes, dict)) or records is None:
            return [], 0, ()
        raw_page = list(islice(_base_iter(records), bounded_size))
    except BaseException:  # noqa: BLE001 - malformed provider page
        return [], 0, ()
    return (
        _clean_records(raw_page, bounded_size),
        len(raw_page),
        _raw_page_fingerprint(raw_page),
    )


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
        # Fast path stays one bounded page when it fills the limit;
        # only a shortfall (corrupt/duplicate/unidentifiable rows ate
        # slots) paginates further, by raw count, until filled or the
        # history is exhausted.
        seen: set[str] = set()
        rows = []
        offset = 0
        seen_pages: set[tuple[str, ...]] = set()
        for _ in range(_MAX_PAGES):
            if len(rows) >= requested_limit:
                break
            page, raw_count, fingerprint = await _read_success_pattern_page(
                graphiti,
                task_type=task_type,
                context_hash=context_hash,
                offset=offset,
                page_size=requested_limit,
            )
            if raw_count == 0 or fingerprint in seen_pages:
                break  # exhausted, or driver is not advancing
            seen_pages.add(fingerprint)
            for row in page:
                key = _run_id_key(row)
                if key is None or key in seen:
                    # No provable identity: cannot dedupe, must not fill
                    # the caller's limit with unidentifiable duplicates.
                    continue
                seen.add(key)
                _strip_receipt(row)
                rows.append(row)
                if len(rows) >= requested_limit:
                    break
            offset += raw_count
            if raw_count < requested_limit:
                break
        return rows[:requested_limit]

    applicable_rows: list[dict] = []
    seen_run_ids: set[str] = set()
    offset = 0
    seen_pages: set[tuple[str, ...]] = set()

    for _ in range(_MAX_PAGES):
        if len(applicable_rows) >= requested_limit:
            break
        page, raw_count, fingerprint = await _read_success_pattern_page(
            graphiti,
            task_type=task_type,
            context_hash=context_hash,
            offset=offset,
            page_size=SUCCESS_PATTERN_PAGE_SIZE,
        )
        if raw_count == 0 or fingerprint in seen_pages:
            break  # exhausted, or driver is not advancing
        seen_pages.add(fingerprint)

        if page:
            fresh = []
            for row in page:
                key = _run_id_key(row)
                if key is None or key in seen_run_ids:
                    continue
                seen_run_ids.add(key)
                fresh.append(row)
            if not fresh:
                break  # no new identity; do not loop forever
            applicable_rows.extend(
                _filter(fresh, available, forbidden, constrained)
            )

        offset += raw_count
        if raw_count < SUCCESS_PATTERN_PAGE_SIZE:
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
    result = await _execute(
        graphiti,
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
    return _rows(result)[: _bounded_limit(limit)]
