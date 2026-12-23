"""Operational recall telemetry kept separate from memory authority.

Telemetry records usage of retrieved object UUIDs and hashed query identity.
It never changes Graphiti facts, confidence, validity, or provenance.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import re
import unicodedata
import weakref
from typing import Iterable

from core.cancellation import cancel_requests, note_outer_cancellation
from core.driver_bounds import bounded_await
from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    FORMAT_MN_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES, MODEL_SEPARATOR_BOX_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    has_identifier_dot_lookalike, has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
)

_MAX_ID_CHARS = 200
_MAX_QUERY_CHARS = 200_000
_MAX_OBJECT_UUIDS = 1_000
_MAX_COUNT = 10**12
_DRIVER_TIMEOUT_SECONDS = 30.0
# Glyphs that render as nothing but are not whitespace/format chars:
# Hangul fillers, braille blank, combining grapheme joiner, object
# replacement. "user\u115f" minted an invisible twin of "user".
# Egyptian full/half blank (U+13441/U+13442, Lo) and the musical null
# notehead (U+1D159, So) too (centre text_utils set): "user"+U+13441
# minted a parallel telemetry partition and a query carrying one
# split into a parallel fingerprint.
_INVISIBLE_BLANKS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
# Mc viramas / musical stems render as nothing (category Mc, so the
# Mn/Me and Cf gates never see them): "hello"+virama split one query
# into a parallel fingerprint. Same set as observer/text_utils;
# a visible Mc such as U+093E stays legit text.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils

# Visual-twin identity for object dedupe in one recall only (same
# registries as Observer/access_gate/config/gateway/memory_ops,
# probed 2026-12-16): "l1" beside "I1", "O0" beside "00", Latin
# "ace" beside Cyrillic "асе" recorded two telemetry rows rendering
# as one object, inflating recall signals. Mixed-script twins were
# already refused by _clean_id; same-script l/I/1, O/0 and case
# twins were not. S/5, Z/2, B/8, rn/m, cl/d stay distinct; the
# first spelling is stored verbatim, later twins drop, and a
# singleton twin-shaped id stays valid.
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

# Sealed import-time copies (2026-12-17 hostile-eq probe): functions
# consult only these, so reassigning a module global to an
# always-True/raising __contains__ registry, a huge/tiny cap, a
# raising translate mapping or a forged helper attests/refuses
# nothing and leaks no KeyboardInterrupt+secret. _DRIVER_TIMEOUT_
# SECONDS stays a test seam, validated exact/finite/bounded below.
from types import MappingProxyType as _MappingProxyType

_SEALED_MAX_ID_CHARS = _MAX_ID_CHARS
_SEALED_MAX_QUERY_CHARS = _MAX_QUERY_CHARS
_SEALED_MAX_OBJECT_UUIDS = _MAX_OBJECT_UUIDS
_SEALED_MAX_COUNT = _MAX_COUNT
_SEALED_DRIVER_TIMEOUT_SECONDS = _DRIVER_TIMEOUT_SECONDS
_SEALED_INVISIBLE_BLANKS = frozenset(_INVISIBLE_BLANKS)
_SEALED_MC_VIRAMAS = frozenset(_MC_VIRAMAS)
_SEALED_FORMAT_MN_GLYPHS = frozenset(FORMAT_MN_GLYPHS)
_SEALED_PATH_BRACKET = frozenset(IDENTIFIER_PATH_BRACKET_LOOKALIKES)
_SEALED_BOX = frozenset(MODEL_SEPARATOR_BOX_LOOKALIKES)
_SEALED_COLON = frozenset(IDENTIFIER_COLON_LOOKALIKES)
_SEALED_SEPARATOR = frozenset(IDENTIFIER_SEPARATOR_LOOKALIKES)
_SEALED_PIPE_BACKSLASH = frozenset(IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES)
_SEALED_IDENTITY_SKELETON = _MappingProxyType(dict(_IDENTITY_SKELETON))
_SEALED_IDENTITY_SKELETON_UPPER = _MappingProxyType(
    dict(_IDENTITY_SKELETON_UPPER))
_SEALED_IDENTITY_SAME_SCRIPT = _MappingProxyType(dict(_IDENTITY_SAME_SCRIPT))
_SEALED_BOUNDED_AWAIT = bounded_await
_SEALED_HAS_DOT_LOOKALIKE = has_identifier_dot_lookalike
_SEALED_HAS_NON_ASCII_DIGIT = has_non_ascii_decimal_digit
_SEALED_IS_MIXED_SCRIPT = is_mixed_script_identifier


def _driver_timeout() -> float:
    value = _DRIVER_TIMEOUT_SECONDS
    if type(value) in (int, float) and 0 < value <= _SEALED_DRIVER_TIMEOUT_SECONDS:
        return float(value)  # NaN/inf/hostile __float__ never reach here
    return _SEALED_DRIVER_TIMEOUT_SECONDS


def _identity_key(value: str) -> str:
    return unicodedata.normalize("NFKC", value.translate(_SEALED_IDENTITY_SKELETON_UPPER)) \
        .translate(_SEALED_IDENTITY_SKELETON_UPPER).casefold() \
        .translate(_SEALED_IDENTITY_SKELETON).translate(_SEALED_IDENTITY_SAME_SCRIPT)


def _isinstance_safe(value, types) -> bool:
    # Classify by real type only: isinstance consults __class__, so a
    # hostile property raising KeyboardInterrupt/SystemExit/custom
    # BaseException escaped verbatim with its secret, and a spoofed
    # __class__=str/list/dict passed the check (2026-12-17 probe:
    # helper spoof + inventing generic stream). type() consults
    # neither; honest subclasses still pass and are read via the
    # base class, spoofs attest nothing. Mirror of core/dedupe_review.
    return issubclass(type(value), types)


def _class_claim_is_real(value) -> bool:
    # Generic-stream arm guard (mirror of core/read_receipts): an
    # object whose __class__ claim raises or disagrees with its real
    # type must not fall through to its inventing __iter__ and attest
    # rows/uuids it never stored. Honest generators/iterables claim
    # their real type and are unchanged.
    try:
        return value.__class__ is type(value)
    except BaseException:
        return False


def _plain_str(value: str) -> str:
    # A str subclass can override strip()/__iter__ and forge identity:
    # EvilStr("mallory").strip() == "owner" minted the owner's partition.
    # Rebuild a plain str from the real stored characters.
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


def _has_visible_base(text: str) -> bool:
    # Punctuation-only ("...", "---", "___") attested a phantom
    # identity/stamp rendering as nothing a reader can name; blank
    # glyphs are excluded despite Lo/So categories (U+1160/U+2800).
    # A bare currency sign ("$"/"€"/"£", Sc) attested the same phantom
    # under LNS: the visible base is a letter, number or So symbol
    # ("$100", "☀" stay legit).
    return any(
        ch not in _SEALED_INVISIBLE_BLANKS
        and (unicodedata.category(ch)[0] in "LN"
             or unicodedata.category(ch) == "So")
        for ch in text
    )


def _clean_id(value, field: str) -> str:
    # Telemetry keys are identity: a bidi/zero-width look-alike user or
    # object must not mint a parallel telemetry partition, and a coerced
    # 123/None/True must not become somebody's recorded usage.
    if not _isinstance_safe(value, str):
        raise ValueError(f"{field} is required for recall telemetry")
    try:
        str.__len__(value)
    except BaseException:  # sync surface, no await: no genuine cancel
        # __class__ spoof: raw TypeError carried the forged type
        # name into logs; refuse clean instead.
        raise ValueError(f"{field} is required for recall telemetry") from None
    # Bound the raw shell before strip(): a 5M-space wrapper around "x"
    # was scanned whole and accepted as a 1-char id. Small padding stays
    # legal (documented strip contract), a huge shell does not.
    # Real stored length: a subclass lying __len__=1 smuggled a
    # 2M-char padding shell past the raw bound.
    if str.__len__(value) > _SEALED_MAX_ID_CHARS + 64:
        raise ValueError(f"{field} is required for recall telemetry")
    try:
        cleaned = _plain_str(value).strip()
    except BaseException:  # stateful __class__ flip str->non-str
        raise ValueError(f"{field} is required for recall telemetry") from None
    if not cleaned or len(cleaned) > _SEALED_MAX_ID_CHARS:
        raise ValueError(f"{field} is required for recall telemetry")
    # NFKC-unstable ids (NFD cafe+U+0301, Angstrom/Kelvin signs,
    # decomposed Hangul jamo) are twins of the composed identity
    # elsewhere in the system; refuse, never fold into it.
    if unicodedata.normalize("NFKC", cleaned) != cleaned:
        raise ValueError(f"{field} must not contain whitespace or control characters")
    if any(
        ch.isspace() or ch in _SEALED_INVISIBLE_BLANKS or ch in _SEALED_MC_VIRAMAS
        or ch in "/\\[]"
        or ch in _SEALED_PATH_BRACKET
            # Box/colon separator twins (central registries): render as
            # "velan|x"/"velan:x" yet keyed a parallel id beside it.
            or ch in _SEALED_BOX
            or ch in _SEALED_COLON
            or ch in _SEALED_SEPARATOR
            # Pipe/backslash twins (central registry): "velan¦x" /
            # "velan∖x" rendered as the separator spelling yet keyed
            # a parallel partition (2026-12-16 Strazh probe).
            or ch in _SEALED_PIPE_BACKSLASH
        or unicodedata.category(ch)[0] in "CZ"
        for ch in cleaned
    ):
        raise ValueError(f"{field} must not contain whitespace or control characters")
    if _SEALED_HAS_DOT_LOOKALIKE(cleaned) or _SEALED_HAS_NON_ASCII_DIGIT(cleaned):
        raise ValueError(f"{field} must not contain whitespace or control characters")
    if _SEALED_IS_MIXED_SCRIPT(cleaned):
        raise ValueError(f"{field} must not mix Cyrillic and Latin letters")
    if not _has_visible_base(cleaned):
        raise ValueError(f"{field} must not contain whitespace or control characters")
    return cleaned


def _record_get(record, key: str):
    # A dict subclass get() invented counts/dates never in storage,
    # and a forged-hash/eq key could answer for a plain key: read
    # stored pairs, exact plain-str keys only.
    if _isinstance_safe(record, dict):
        try:
            stored_items = dict.items(record)
        except BaseException:  # stateful __class__ flip dict->non-dict
            return None
        for stored_key, stored_value in stored_items:
            if type(stored_key) is str and stored_key == key:
                return stored_value
        return None
    # Live Neo4j records are mapping-like, not dicts; garbage records
    # attest nothing instead of crashing the reader. The getattr
    # itself can be a raising property: its raw message (secrets,
    # forged log lines) must not leak either (2026-12-16).
    # BaseException too (2026-12-17 probe): a forged
    # KeyboardInterrupt/SystemExit/custom BaseException from the
    # property/getter/getitem escaped verbatim with its message;
    # sync caller code, no await point, nothing genuine to swallow.
    try:
        getter = getattr(record, "get", None)
    except BaseException:
        return None
    if callable(getter):
        try:
            return getter(key)
        except BaseException:
            return None
    try:
        return record[key]
    except BaseException:
        return None


def _clean_count(value) -> int:
    # Non-authoritative signals: garbage attests nothing (0), it never
    # crashes the reader and never invents a count. Exact int only: an
    # int subclass with lying __le__/__repr__ attested 10**30 as a count
    # and poisoned downstream repr/json.
    if type(value) is not int:
        return 0
    return value if 0 <= value <= _SEALED_MAX_COUNT else 0


def _bounded_records(result) -> list:
    # A None/hostile result attests nothing instead of crashing with a
    # leaked AttributeError; at most 2 rows are read (1 expected, a 2nd
    # proves duplicate identity), so an endless records stream is bounded.
    try:
        records = result.records
    except BaseException:  # hostile property, sync surface
        return []
    # A list/tuple subclass __iter__ invented rows over empty
    # storage; read the stored container via the base class.
    # Classify once: a stateful __class__ flipping between checks
    # must not route a non-list into list.__iter__ (raw TypeError).
    _is_list = _isinstance_safe(records, list)
    _is_tuple = not _is_list and _isinstance_safe(records, tuple)
    _is_set = not (_is_list or _is_tuple) and _isinstance_safe(records, set)
    _is_frozen = not (_is_list or _is_tuple or _is_set) \
        and _isinstance_safe(records, frozenset)
    try:
        if _is_list:
            records = list.__iter__(records)
        elif _is_tuple:
            records = tuple.__iter__(records)
        elif _is_set or _is_frozen:
            # Set subclass __iter__ invented recall_count=999 over
            # empty storage (2026-12-16 probe).
            records = (set.__iter__(records) if _is_set
                       else frozenset.__iter__(records))
        elif _isinstance_safe(records, dict):
            # A dict is not a row stream; a dict subclass __iter__
            # invented recall_count=999 over empty storage (2026-12-16
            # Strazh probe). Attest nothing.
            return []
        elif not _class_claim_is_real(records):
            # Spoofed/raising __class__ claim + inventing __iter__
            # attested forged rows; honest streams claim real type.
            return []
    except BaseException:  # stateful __class__ flip container->non
        return []
    rows = []
    try:
        for row in records:
            rows.append(row)
            if len(rows) >= 2:
                break
    except BaseException:
        # A stream dying mid-iteration is a partial read: rows-so-far
        # would attest as complete (a duplicate identity past the
        # death stays invisible). Attest nothing instead.
        return []
    return rows


async def _execute(driver, query, **kwargs):
    # A hung driver hung recall forever and its raw error (bolt URI,
    # credentials in message) leaked to the caller. Bound it and
    # fail clean; cancellation still propagates. bounded_await, not
    # wait_for: a driver swallowing CancelledError hung wait_for
    # forever, and one returning after swallowing it had its forged
    # success attested (2026-12-16 probe).
    # Evaluate the sync driver surface separately (2026-12-17
    # probe): execute_query(...) raising KeyboardInterrupt/
    # SystemExit/custom BaseException -- or a forged sync
    # CancelledError masquerading as outer cancellation -- escaped
    # before bounded_await ever saw a coroutine. No query was
    # attempted, so it is a clean store failure, not cancellation.
    try:
        awaitable = driver.execute_query(query, **kwargs)
    except BaseException:
        raise RuntimeError("recall telemetry store unavailable") from None
    try:
        return await _SEALED_BOUNDED_AWAIT(
            awaitable,
            timeout=_driver_timeout(),
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        raise RuntimeError("recall telemetry store unavailable") from None


_SURROGATES = re.compile("[\ud800-\udfff]")
_FORMAT_CHARS = re.compile(
    "[\u00ad\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f\ufeff]"
)
# Non-whitespace Cc controls render as nothing yet split one query
# into parallel fingerprints ("hel\x00lo" != "hello"); whitespace
# controls (\t\n\v\f\r, \x1c-\x1f, NEL \x85) stay word separators.
_CONTROL_CHARS = re.compile("[\x00-\x08\x0e-\x1b\x7f-\x84\x86-\x9f]")
_SEALED_SURROGATES = _SURROGATES
_SEALED_FORMAT_CHARS = _FORMAT_CHARS
_SEALED_CONTROL_CHARS = _CONTROL_CHARS


def query_fingerprint(query: str) -> str:
    if not _isinstance_safe(query, str):
        raise ValueError("query must be a string")
    try:
        query_len = str.__len__(query)
    except BaseException:
        raise ValueError("query must be a string") from None
    if query_len > _SEALED_MAX_QUERY_CHARS:  # lying __len__ bypass
        raise ValueError("query is too large to fingerprint")
    # Lone surrogates cannot be UTF-8 encoded; replace like text_utils
    # instead of crashing the receipt/telemetry path. Canonicalise so
    # the same query typed differently is one identity, not parallel
    # partitions: NFKC (fullwidth/NFD twins), format chars removed
    # (ZWSP/bidi inside a word), casefold (STRASSE == straße). Punctu-
    # ation stays significant: this hash also binds context receipts.
    try:
        plain_query = _plain_str(query)
    except BaseException:  # stateful __class__ flip str->non-str
        raise ValueError("query must be a string") from None
    safe = _SEALED_SURROGATES.sub("\ufffd", plain_query)
    safe = _SEALED_CONTROL_CHARS.sub(
        "", _SEALED_FORMAT_CHARS.sub("", unicodedata.normalize("NFKC", safe)))
    # The format-char list was not exhaustive: other Cf chars
    # (U+0600, U+0890, ...) and invisible blanks split one query
    # into parallel fingerprints. Drop every Cf / blank glyph.
    if not safe.isascii():  # Cf/blanks are non-ASCII; fast path
        # Private-use/noncharacter/enclosing-mark/variation-selector
        # glyphs render as nothing (or only decorate the previous
        # glyph) yet split one query into parallel fingerprints:
        # "hello" + U+E000 / U+FE0F / U+20DD != "hello".
        safe = "".join(
            ch for ch in safe
            if ch not in _SEALED_INVISIBLE_BLANKS
            and ch not in _SEALED_MC_VIRAMAS
            # FORMAT_MN glyphs (Mongolian FVS, Egyptian mirror/damage
            # modifiers, Khitan filler) render as nothing but carry
            # Mn, so the category gate below never saw them.
            and ch not in _SEALED_FORMAT_MN_GLYPHS
            and unicodedata.category(ch) not in ("Cf", "Co", "Cn", "Me")
            and not ("\ufe00" <= ch <= "\ufe0f"
                     or "\U000e0100" <= ch <= "\U000e01ef")
        )
    normalized = " ".join(safe.casefold().split())
    # An invisible-only query (private-use / noncharacter / mark
    # only) attested a real fingerprint; require a visible base.
    # Punctuation/currency-only ("...", "$", "___") is the same
    # phantom: no letter, number or So symbol a reader can name.
    if not normalized or not _has_visible_base(normalized):
        raise ValueError("query is empty")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


# Constraints are schema, not per-recall work: creating them on every
# record_recall cost 2 of its 3 graph round trips, and concurrent first
# recalls raced duplicate DDL. Ensure once per driver instead; concurrent
# callers share the in-flight task, a failure is not cached (next call
# retries), and force=True re-runs after an external schema reset.
_constraint_tasks: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_constraint_tasks_by_id: dict = {}
_SEALED_CONSTRAINT_TASKS_BY_ID = _constraint_tasks_by_id


async def _create_recall_constraints(driver) -> None:
    await _execute(driver,
        """
        CREATE CONSTRAINT recall_telemetry_unique IF NOT EXISTS
        FOR (r:RecallTelemetry)
        REQUIRE (r.user_id, r.object_uuid) IS UNIQUE
        """
    )
    await _execute(driver,
        """
        CREATE CONSTRAINT recall_query_unique IF NOT EXISTS
        FOR (q:RecallQuery)
        REQUIRE (q.user_id, q.query_hash) IS UNIQUE
        """
    )


def _cached_constraint_task(driver):
    # Identity-keyed: two drivers with __eq__==True/shared __hash__
    # shared one task, so DDL never ran on the second driver.
    try:
        entry = _SEALED_CONSTRAINT_TASKS_BY_ID.get(id(driver))
    except BaseException:
        return None, False
    if type(entry) is not tuple or len(entry) != 2:
        return None, False
    ref, task = entry
    alive = ref() if _isinstance_safe(ref, weakref.ref) else ref
    return (task if alive is driver else None), False


def _store_constraint_task(driver, task, weak: bool) -> None:
    if len(_SEALED_CONSTRAINT_TASKS_BY_ID) >= 128:
        for key in list(dict.keys(_SEALED_CONSTRAINT_TASKS_BY_ID)):
            try:
                r, t = dict.__getitem__(_SEALED_CONSTRAINT_TASKS_BY_ID, key)
                dead = t.done() or (_isinstance_safe(r, weakref.ref) and r() is None)
            except BaseException:  # poisoned entry: drop, never leak
                dead = True
            if dead:
                dict.pop(_SEALED_CONSTRAINT_TASKS_BY_ID, key, None)
    try:
        ref = weakref.ref(driver, lambda _r, k=id(driver):
                            dict.pop(_SEALED_CONSTRAINT_TASKS_BY_ID, k, None))
    except BaseException:  # not weak-referenceable/hostile: strong ref
        ref = driver
    _SEALED_CONSTRAINT_TASKS_BY_ID[id(driver)] = (ref, task)


def _drop_constraint_task(driver, task, weak: bool) -> None:
    entry = _SEALED_CONSTRAINT_TASKS_BY_ID.get(id(driver))
    if entry is not None and entry[1] is task:
        del _SEALED_CONSTRAINT_TASKS_BY_ID[id(driver)]


def _driver_of(graphiti):
    # A raising driver property leaked its raw message (bolt URI,
    # credentials, forged log lines) past _execute's clean failure,
    # because the attribute access happened before the call
    # (2026-12-16 Strazh probe).
    try:
        return graphiti.driver
    except BaseException:  # forged KI/SystemExit escaped verbatim
        raise RuntimeError("recall telemetry store unavailable") from None


async def ensure_recall_constraints(graphiti, *, force: bool = False, _driver=None) -> None:
    force = force is True  # hostile __bool__ must not leak/attest
    driver = _driver_of(graphiti) if _driver is None else _driver
    task, weak = _cached_constraint_task(driver)
    loop = asyncio.get_running_loop()
    if task is not None and (task.get_loop() is not loop or task.cancelled()):
        _drop_constraint_task(driver, task, weak)
        task = None
    if task is not None and task.done() and task.exception() is not None:
        # A failure that completed while nobody waited (its caller
        # cancelled; shield kept the DDL alive) sat in the cache and
        # the next caller got the stale failure instead of the retry
        # the contract promises (2026-12-16 probe). Drop and retry.
        _drop_constraint_task(driver, task, weak)
        task = None
    if task is None or force:
        if task is not None and not task.done():
            try:
                await asyncio.shield(task)  # never race an in-flight DDL
            except asyncio.CancelledError:
                if not task.cancelled():
                    note_outer_cancellation()
                if cancel_requests(asyncio.current_task()):
                    raise  # caller's own cancellation, not the DDL's
            except Exception:
                pass  # in-flight attempt failed; force still recreates
        task = asyncio.ensure_future(_create_recall_constraints(driver))
        _store_constraint_task(driver, task, weak)
    try:
        await asyncio.shield(task)
    except BaseException:
        if task.done() and not task.cancelled() and task.exception() is not None:
            _drop_constraint_task(driver, task, weak)  # failure retries next call
        raise


async def record_recall(graphiti, *, user_id: str, query: str, object_uuids: Iterable[str]) -> dict:
    """Record bounded usage metadata for retrieved objects.

    Query text is not persisted; only SHA-256 fingerprint is stored.
    """
    user_id = _clean_id(user_id, "user_id")
    if object_uuids is None or _isinstance_safe(object_uuids, (str, bytes, dict)):
        # A bare string used to record one telemetry row per character;
        # a dict recorded its keys. Neither is a list of retrieved ids.
        raise ValueError("object_uuids must be an iterable of ids")
    seen: dict[str, str] = {}
    scanned = 0
    # A container subclass __iter__ invented victim uuids over
    # empty storage; read stored containers via the base class.
    # Generators stay caller-trusted (bounded by the scan cap).
    _is_list = _isinstance_safe(object_uuids, list)
    _is_tuple = not _is_list and _isinstance_safe(object_uuids, tuple)
    _is_set = not (_is_list or _is_tuple) \
        and _isinstance_safe(object_uuids, set)
    _is_frozen = not (_is_list or _is_tuple or _is_set) \
        and _isinstance_safe(object_uuids, frozenset)
    if _is_list:
        object_uuids = list.__iter__(object_uuids)
    elif _is_tuple:
        object_uuids = tuple.__iter__(object_uuids)
    elif _is_set or _is_frozen:
        object_uuids = set.__iter__(object_uuids) if _is_set \
            else frozenset.__iter__(object_uuids)
    elif not _class_claim_is_real(object_uuids):
        raise ValueError("object_uuids must be an iterable of ids")
    try:
        iterator = iter(object_uuids)
    except BaseException:
        raise ValueError("object_uuids must be an iterable of ids") from None
    while True:
        try:
            value = next(iterator)
        except StopIteration:
            break
        except BaseException:
            # A dying generator attests nothing and leaks no message.
            raise ValueError("object_uuids could not be read") from None
        scanned += 1
        if scanned > _SEALED_MAX_OBJECT_UUIDS:
            raise ValueError("too many object_uuids for one recall")
        try:
            blank = _isinstance_safe(value, str) \
                and str.__len__(value) <= _SEALED_MAX_ID_CHARS + 64 \
                and not _plain_str(value).strip()
        except BaseException:
            blank = False  # __class__ spoof: _clean_id refuses clean
        if blank:
            continue  # blank slots attest nothing, as before
        cleaned = _clean_id(value, "object_uuid")
        # First spelling wins; a visual twin later in the same
        # recall is the same object, not a second signal.
        seen.setdefault(_identity_key(cleaned), cleaned)
    uuids = sorted(seen.values())
    if not uuids:
        return {"recorded": 0, "query_hash": None, "authoritative": False}
    qhash = query_fingerprint(query)
    # Snapshot once: a driver property returning a new driver per
    # access got constraints on A and the write on B.
    driver = _driver_of(graphiti)
    await ensure_recall_constraints(graphiti, _driver=driver)
    sent = len(uuids)
    result = await _execute(driver,
        """
        MERGE (q:RecallQuery {user_id:$user_id, query_hash:$query_hash})
        ON CREATE SET q.first_seen_at=datetime(), q.count=0
        SET q.count=q.count+1, q.last_seen_at=datetime()
        WITH q
        UNWIND $object_uuids AS object_uuid
        MERGE (r:RecallTelemetry {user_id:$user_id, object_uuid:object_uuid})
        ON CREATE SET r.recall_count=0, r.first_recalled_at=datetime()
        SET r.recall_count=r.recall_count+1, r.last_recalled_at=datetime()
        MERGE (r)-[seen:SEEN_IN_QUERY]->(q)
        ON CREATE SET seen.first_seen_at=datetime(), seen.count=0
        SET seen.count=seen.count+1, seen.last_seen_at=datetime()
        RETURN count(r) AS recorded
        """,
        user_id=user_id,
        query_hash=qhash,
        object_uuids=list(uuids),  # driver mutation must not widen the bound
    )
    rows = _bounded_records(result)
    # Duplicate result rows: neither copy speaks for the write.
    raw_recorded = _record_get(rows[0], "recorded") if len(rows) == 1 else 0
    recorded = _clean_count(raw_recorded)
    if recorded > sent:
        recorded = 0  # the write cannot attest more rows than it sent
    return {"recorded": recorded, "query_hash": qhash, "authoritative": False}


async def read_recall_signals(graphiti, *, user_id: str, object_uuid: str) -> dict:
    user_id = _clean_id(user_id, "user_id")
    object_uuid = _clean_id(object_uuid, "object_uuid")
    result = await _execute(_driver_of(graphiti),
        """
        MATCH (r:RecallTelemetry {user_id:$user_id, object_uuid:$object_uuid})
        OPTIONAL MATCH (r)-[:SEEN_IN_QUERY]->(q:RecallQuery {user_id:$user_id})
        RETURN coalesce(r.recall_count,0) AS recall_count,
               count(DISTINCT q.query_hash) AS unique_queries,
               r.first_recalled_at AS first_recalled_at,
               r.last_recalled_at AS last_recalled_at
        """,
        user_id=user_id,
        object_uuid=object_uuid,
    )
    rows = _bounded_records(result)
    if len(rows) != 1:
        # No row: nothing recorded. Duplicate rows (unique constraint
        # broken/absent): neither copy speaks, picking rows[0] silently
        # understated usage.
        return {
            "recall_count": 0,
            "unique_queries": 0,
            "first_recalled_at": None,
            "last_recalled_at": None,
            "authoritative": False,
        }
    record = rows[0]

    def _stamp(value):
        # Only inert stamps pass: a bounded plain string without
        # control/format/separator chars, or a real date/datetime.
        # Hostile objects and newline/bidi strings attested verbatim
        # before and poisoned logs/json downstream.
        # Exact types only: a datetime subclass with lying
        # isoformat()/repr attested a different moment downstream.
        if type(value) is datetime.date and \
                type(value) is not datetime.datetime:
            return value
        if type(value) is datetime.datetime:
            # A tzinfo stating an unknown offset (utcoffset() None)
            # was read as local time by _moment's astimezone(); the
            # central contract refuses it (2026-12-17 probe).
            if value.tzinfo is not None:
                from core.datetime_utils import normalize_dt

                if normalize_dt(value) is None:
                    return None
            return value
        if type(value) is str and len(value) <= 64:
            # Only a real ISO moment attests, judged by the central
            # contract: the partial regex here refused "-00:00"/
            # "+00:60" but twin spellings bare fromisoformat silently
            # normalises -- arbitrary separator, overprecise fraction,
            # week without weekday, misplaced fraction, basic-format
            # "-0000"/"+0060", fraction in the offset -- attested
            # verbatim while normalize_dt refused the same string
            # (2026-12-17 probe). Padded stamps stay refused, as
            # fromisoformat refused them; the honest stamp itself is
            # still returned verbatim.
            if value != value.strip(" "):
                return None
            from core.datetime_utils import normalize_dt

            if normalize_dt(value) is None:
                return None
            return value  # future pair dropped below, both stamps
        return None

    recall_count = _clean_count(_record_get(record, "recall_count"))
    # Unique queries cannot exceed total recalls; an impossible pair
    # (2 recalls, 999 unique) attests only the consistent bound.
    unique_queries = min(
        _clean_count(_record_get(record, "unique_queries")), recall_count
    )
    first_stamp = _stamp(_record_get(record, "first_recalled_at"))
    last_stamp = _stamp(_record_get(record, "last_recalled_at"))
    # A first-after-last pair is self-contradicting provenance:
    # neither stamp speaks (comparable shapes only).
    if recall_count == 0:
        # Stamps without a single recall are self-contradicting
        # provenance: nothing was recalled, yet a moment attests.
        first_stamp = last_stamp = None
    def _moment(stamp):
        # Aware stamps convert to UTC before the tzinfo drops:
        # stripping it compared wall clocks, so a first stamp 25.5 h
        # after the last in UTC attested as a consistent pair
        # (2026-12-16 Strazh probe).
        if type(stamp) is datetime.datetime:
            if stamp.tzinfo is not None:
                stamp = stamp.astimezone(datetime.timezone.utc)
            return stamp.replace(tzinfo=None)
        if type(stamp) is datetime.date:
            return datetime.datetime(stamp.year, stamp.month, stamp.day)
        if type(stamp) is str:  # cross-shape pairs must compare too
            try:
                parsed = datetime.datetime.fromisoformat(
                    stamp.replace("Z", "+00:00"))
            except ValueError:
                d = datetime.date.fromisoformat(stamp)
                return datetime.datetime(d.year, d.month, d.day)
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(datetime.timezone.utc)
            return parsed.replace(tzinfo=None)
        return None
    try:
        first_moment, last_moment = _moment(first_stamp), _moment(last_stamp)
        horizon = datetime.datetime.now(
            datetime.timezone.utc).replace(tzinfo=None) + datetime.timedelta(days=1)
        if (first_moment is not None and first_moment > horizon) or (
                last_moment is not None and last_moment > horizon):
            first_stamp = last_stamp = None  # future moment attests nothing
        elif first_stamp is not None and last_stamp is not None and (
            first_moment is not None and last_moment is not None
            and first_moment > last_moment
        ):
            # Moments only: raw string order across offsets dropped
            # honest pairs ("01:00+14:00" before "00:30-12:00" UTC).
            first_stamp = last_stamp = None
    except BaseException:  # hostile tzinfo astimezone, sync surface
        first_stamp = last_stamp = None
    return {
        "recall_count": recall_count,
        "unique_queries": unique_queries,
        "first_recalled_at": first_stamp,
        "last_recalled_at": last_stamp,
        "authoritative": False,
    }
