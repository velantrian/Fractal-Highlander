"""Server-side read receipts: the verifiable link between what an MCP client was shown and what it writes back.

``memory.search_knowledge`` stores, for the items it actually delivered, one ``:FractalReadReceipt`` node: owner,
issue time and expiry, the global erasure revision, and per source its type, UUID, group and SHA-256 of the text
that was delivered (before display truncation). The client receives only the random receipt id.

A write that declares itself a retelling (``derived_from``) names the receipt and the source UUIDs. Before Graphiti is
called, and again inside the atomic finalization of every stored chunk, the server checks that the receipt exists,
belongs to this owner, has not expired, lists every named source, and that each source still exists, is visible and
still has exactly the text that was delivered. The receipt proves that the system SHOWED these sources; it does not
prove that the text the client wrote semantically uses them - the lineage it creates is therefore conservative.

Refusals (``ReadReceiptRejected.code``): bad_request, unknown_receipt, receipt_malformed (stored receipt cannot
be trusted: unparseable sources, duplicate source uuids, bad revision), receipt_not_applicable (other owner),
receipt_expired, source_not_in_receipt, source_missing, source_not_visible, source_changed.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import islice
from uuid import uuid4

from core.driver_bounds import bounded_await
from core.erasure_guard import LOCK_ERASURE_CONTROL, visible_node
from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES, MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike, has_non_ascii_decimal_digit,
    is_mixed_script_identifier, strict_json_float,
)

RECEIPT_TTL_SECONDS = 3600
MAX_SOURCES = 50
# Clock/storage skew tolerated when bounding a stored receipt window:
# issue stamps exactly TTL, so anything beyond TTL+skew, issued in the
# future beyond skew, or already past expiry is not a receipt we issued
# (a hand-built/tampered node expiring in 2126 verified forever before
# the window was bounded in Python, 2026-12-16 probe).
_RECEIPT_SKEW_SECONDS = 300
_DRIVER_TIMEOUT_SECONDS = 180.0
_CLEANUP_TIMEOUT_SECONDS = 5.0

_KIND = {"episode": "Episodic", "entity": "Entity", "Episodic": "Episodic", "Entity": "Entity"}

_MAX_ID_CHARS = 512
# Receipt text is capped at 20k by the retrieval caller; 1M here is a generous
# bound so a hostile/buggy caller or stored row cannot make sha() copy and
# hash unbounded text. Scans are bounded separately from unique caps: an
# endless stream of invalid/duplicate entries must not hang issue/verify.
MAX_TEXT_CHARS = 1_000_000
_MAX_SCANNED = 10_000
_MAX_STORED_SOURCES_CHARS = 200_000
_MAX_REVISION = 10**12


def _isinstance_safe(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped
    # verbatim with its secret at every unwrapped site below
    # (delivered_text, _rows records, issue items/item, verify
    # source_ids, merge receipt; 2026-12-17 probe 24/32 leaked).
    # A spoofed (non-raising) __class__ was the residual: it passed
    # isinstance, then the unbound base reads (list.__iter__ etc.)
    # crashed _rows/issue with a raw TypeError instead of the clean
    # refusal (2026-12-17 spoof probe 6/10). Classify by real type:
    # never consults __class__, real subclasses still read via the
    # base class, anything else is honestly "not that type".
    return issubclass(type(value), types)


def _plain_str(value, max_chars: int) -> str | None:
    """Rebuild a str without subclass hooks, or None if not a bounded str.

    A str subclass can lie in strip()/encode()/__eq__: EncodeStr("shown")
    hashed the bytes of a different text, so the receipt attested a text the
    client was never shown. Joining iterates the real characters and yields
    an exact str; length is read via str.__len__ before any copy is made."""
    # __class__ spoof: isinstance passes, str.__len__ raises TypeError
    # whose message carries the forged type name (log-forging).
    try:
        if not _isinstance_safe(value, str) or str.__len__(value) > max_chars:
            return None
    except BaseException:
        # Sync surface, no await point: a forged KeyboardInterrupt/
        # SystemExit/custom BaseException here is not genuine
        # cancellation and must not escape with its message
        # (2026-12-17 probe, same mirror as memory_doctor).
        return None
    # NOT "".join(value): a subclass __iter__ invented a different
    # identity/text ("owner" -> "mallory", sha of unshown text) and an
    # endless __iter__ hung past the stored-length cap (2026-12-16
    # probe). Slice rebuild reads the real stored characters.
    return value if type(value) is str else str.__getitem__(value, slice(None))


# Invisible despite a letter/symbol category: Hangul fillers, braille
# pattern blank, object replacement character, Egyptian full/half blank
# (Lo) and musical null notehead (So) — a blank alone attested an owner
# and blank-only text was attested as delivered content.
_INVISIBLE_BLANKS = frozenset(
    "\u115f\u1160\u3164\uffa0\u2800\u303f\ufffc\U00013441\U00013442\U0001d159")

# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so the Cc/Cf
# refusal missed them; they were refused only incidentally by the
# mixed-script check, which is a heuristic, not this guarantee.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc-class viramas render as nothing after a base letter (unlike visible
# Mc vowel signs), so "owner" + U+A9C0 minted a twin partition past the
# Mn/Me refusal that NFKC stability gives combining marks.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _has_visible_base(value: str) -> bool:
    """A letter/digit/other-symbol a human can actually read:
    punctuation/currency/math-only identities ("...", "///", "$", "+")
    attested a phantom owner/source; "$100"/"☀" stay legal."""
    return any((unicodedata.category(ch)[0] in "LN"
                or unicodedata.category(ch) == "So")
               and ch not in _INVISIBLE_BLANKS for ch in value)


def _has_visible_text(value: str) -> bool:
    """Visible delivered text: punctuation/emoji count, invisible-only
    (blank glyphs, private-use, combining/virama marks) does not — a
    receipt must not attest content the client was never shown."""
    return any(unicodedata.category(ch)[0] in "LNSP"
               and ch not in _INVISIBLE_BLANKS for ch in value)


def _clean_id(value) -> str | None:
    """Exact clean identity or None: padded, bidi/zero-width, surrogate or
    Cyrillic/Latin homoglyph variants render as an existing owner/source yet
    compare different, minting a parallel receipt partition. No silent
    stripping here: issue and verify must agree on the exact string.

    Cn (unassigned, incl. noncharacters) and Co (private-use) render as
    nothing or as a local glyph, and the blank glyphs above are invisible
    despite Lo/So categories: "owner\\ue000" minted a twin partition beside
    "owner". A decomposed (NFD) spelling is the same twin: "cafe\\u0301"
    passed beside NFC "café" because NFKC composition inside the mixed-
    script check hid the mark. Require the exact string to already be
    NFKC-stable (which also refuses compatibility spellings), never
    canonicalise silently: issue and verify must agree byte for byte."""
    plain = _plain_str(value, _MAX_ID_CHARS)
    if not plain or plain != plain.strip():
        return None
    if any(ch.isspace() for ch in plain):
        return None
    # Path/bracket twins (central registry, same refusal as erasure /
    # authorship / ingest for the same owner/group ids):
    # "personal<U+2044>x" minted a receipt owner rendering as the
    # partition escape "personal/x", U+3010/U+3011 forged "[personal]";
    # a receipt under the twin never matches the real owner.
    if any(ch in "/\\[]" or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
        # Box/colon separator twins (central registries): render as
        # "velan|x"/"velan:x" yet keyed a parallel id beside it.
        or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
        or ch in IDENTIFIER_COLON_LOOKALIKES
        # Dash/underscore/apostrophe twins (central registry):
        # "velan<U+2010>x" minted a parallel owner beside "velan-x".
        or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
           for ch in plain):
        return None
    # Dot twins outside native context + non-ASCII decimal digits
    # ("velan<U+00B7>x", "velan<U+0661>") keyed parallel partitions.
    if has_identifier_dot_lookalike(plain) or has_non_ascii_decimal_digit(plain):
        return None
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp", "Cn", "Co"}
           or ch in _INVISIBLE_BLANKS or ch in _FORMAT_MN
           or ch in _MC_VIRAMAS for ch in plain):
        return None
    if not _has_visible_base(plain):
        return None
    if unicodedata.normalize("NFKC", plain) != plain:
        return None
    if is_mixed_script_identifier(plain):
        return None
    return plain


# Visual-twin identity (same registries as Observer/access_gate/
# config/gateway/memory_ops, probed 2026-12-16): exact dedupe let
# sources "l1"/"I1", "O0"/"00", "ace"/all-Cyrillic "асе", "log1"/
# "logl" attest as two independent sources in one receipt, verify
# as two distinct claims, parse from storage, and merge as two
# lineage ids. Upper twins fold before casefold so В/B, Н/H, Т/T,
# Η/H, Μ/M, Ν/N, Ζ/Z survive. S/5, Z/2, B/8, rn/m, cl/d stay
# distinct; stored ids stay verbatim and matching stays exact --
# a twin is only dropped/refused beside its twin in one set,
# never folded into the other's place.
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
    return unicodedata.normalize("NFKC", value.translate(_IDENTITY_SKELETON_UPPER)) \
        .translate(_IDENTITY_SKELETON_UPPER).casefold() \
        .translate(_IDENTITY_SKELETON).translate(_IDENTITY_SAME_SCRIPT)


def _exact_revision(value) -> int | None:
    """Exact bounded int or None: an int subclass with lying __lt__ let a
    negative revision attest, and EqInt(0) == 1 faked a completed merge."""
    if type(value) is not int or not 0 <= value <= _MAX_REVISION:
        return None
    return value


def _parse_stamp(value) -> datetime | None:
    """One stored receipt stamp as an aware UTC datetime, or None.

    The verify query renders stamps with ``toString(...)`` so a real
    driver returns ISO text; an exact aware ``datetime`` is also
    accepted for other stores. Naive, date-only, garbage or subclass
    stamps attest nothing: the window bound below is only as honest as
    the stamps it reads."""
    from core.datetime_utils import normalize_dt

    if type(value) is datetime:
        if value.tzinfo is None:
            return None
        # Central contract: a tzinfo whose utcoffset() is None states an
        # unknown offset, yet astimezone() read it as local time; a
        # shifting foreign tzinfo likewise attested a moment it never
        # stated (2026-12-17 probe).
        return normalize_dt(value)
    plain = _plain_str(value, 64)
    if plain is None:
        return None
    raw = plain.strip(" ")
    # An explicit offset must be stated (naive/date-only attest
    # nothing); the spelling itself is judged by normalize_dt, which
    # refuses the twin spellings bare fromisoformat attested here --
    # arbitrary separators, overprecise fractions, overflowing offset
    # components ("+00:60" carried to +01:00, shifting the receipt
    # window), week dates without a weekday, misplaced fractions and
    # the RFC 3339 unknown offset "-00:00" (2026-12-17 probe).
    import re

    if not (raw.endswith(("Z", "z")) or re.search(
            r"[Tt ]\d.*[+-]\d{2}(?::?\d{2})?(?::?\d{2})?$", raw)):
        return None
    return normalize_dt(raw)


def _receipt_window_state(row: dict, now: datetime) -> str:
    """'ok' | 'expired' | 'malformed' for a stored receipt row.

    The DB-side ``expired`` flag alone left the window unbounded: a
    hand-built node issued in 2016 and expiring in 2126 verified
    forever (2026-12-16 probe). Issue stamps exactly
    RECEIPT_TTL_SECONDS, so a longer window, a future issue beyond
    skew, or unparseable/missing stamps are malformed; a window that
    merely ran out is expired even if the flag lies."""
    issued = _parse_stamp(row.get("issued_at"))
    expires = _parse_stamp(row.get("expires_at"))
    if issued is None or expires is None or expires <= issued:
        return "malformed"
    if (expires - issued).total_seconds() > RECEIPT_TTL_SECONDS + _RECEIPT_SKEW_SECONDS:
        return "malformed"
    if issued > now + timedelta(seconds=_RECEIPT_SKEW_SECONDS):
        return "malformed"
    if expires <= now:
        return "expired"
    return "ok"


_MAX_ROW_KEYS = 128


def _plain_row(record) -> dict | None:
    """One driver record as an exact dict with exact-str keys, or None.

    dict(record) alone keeps subclass keys whose overridden __hash__/__eq__
    can answer a lookup for a different key; rebuilding keys as plain strs
    makes every later .get() mean what it says. Values are validated plain
    at each use site.

    The key scan is bounded before any copy: dict(record) materialised a
    hostile mapping whole (200k keys copied to read the four a receipt row
    legitimately has), and an endless keys() stream hung it. A real receipt
    or source row has a handful of fields; more than _MAX_ROW_KEYS keys is
    not a row we issued a query for, so it is refused, not trimmed."""
    try:
        if _isinstance_safe(record, dict):
            # Base-class view reads the real storage, ignoring subclass
            # items()/keys() overrides.
            pairs = islice(dict.items(record), _MAX_ROW_KEYS + 1)
            items = [(key, val) for key, val in pairs]
        else:
            keys = record.keys()
            items = []
            for key in islice(iter(keys), _MAX_ROW_KEYS + 1):
                items.append((key, record[key]))
    except BaseException:
        # keys()/iter()/__getitem__ are caller code: forged
        # KeyboardInterrupt/SystemExit/custom BaseException with a
        # secret-bearing message escaped verbatim (2026-12-17 probe).
        # Sync surface, no genuine cancellation to swallow.
        return None
    if len(items) > _MAX_ROW_KEYS:
        return None
    row: dict = {}
    for key, val in items:
        plain_key = _plain_str(key, 128)
        if plain_key is None:
            continue
        if plain_key in row:
            # Two stored keys plainify to one (forged-hash EvilKey
            # shadowed the real "u"): ambiguous row attests nothing,
            # first-wins let the forgery speak.
            return None
        row[plain_key] = val
    return row


class ReadReceiptRejected(ValueError):
    """A write cannot be linked to the read it claims to derive from; nothing was written."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


@dataclass(frozen=True)
class VerifiedReceipt:
    receipt_id: str
    revision: int
    sources: tuple[dict, ...]            # {"type","uuid","group_id","text"} as verified just now
    source_ids: tuple[str, ...] = field(default=())

    def checks(self) -> list[dict]:
        """The per-source expectations a later atomic statement re-verifies (exact current text).

        One expectation per uuid, first wins: a duplicated check would make the atomic
        ``size(...) = size($source_checks)`` guard count the same source twice.

        Sources are re-validated plain and bounded: a hand-built receipt with
        lying dicts, subclass strings or an endless sources tuple must raise
        here, not smuggle forged expectations into the atomic statement."""
        # Snapshot once: a subclass property answered the len check
        # with ("s1",) and iteration with 200k sources (2026-12-16).
        try:
            sources = self.sources
        except BaseException:
            # Subclass property is caller code; forged BaseException
            # escaped with its message (2026-12-17 probe).
            raise ValueError("invalid read receipt sources") from None
        if type(sources) not in (tuple, list) or len(sources) > _MAX_SCANNED:
            raise ValueError("invalid read receipt sources")
        seen: set[str] = set()
        out = []
        total_text = 0
        for s in sources:
            if type(s) is not dict or set(s) != {"type", "uuid", "group_id", "text"}:
                raise ValueError("invalid read receipt source")
            uuid = _clean_id(s["uuid"])
            kind = _plain_str(s["type"], 16)
            group_id = None if s["group_id"] is None else _clean_id(s["group_id"])
            text = _plain_str(s["text"], MAX_TEXT_CHARS)
            if (uuid is None or kind not in ("Episodic", "Entity")
                    or (s["group_id"] is not None and group_id is None)
                    or text is None or not _has_visible_text(text)):
                raise ValueError("invalid read receipt source")
            if _identity_key(uuid) in seen:
                continue
            # Total bound: 10k sources x 1M text hashed ~12s CPU in
            # one call; legit receipts hold <=MAX_SOURCES x 20k.
            total_text += len(text)
            if total_text > MAX_TEXT_CHARS:
                raise ValueError("invalid read receipt sources")
            seen.add(_identity_key(uuid))
            # sha256 is computed here, never taken from the caller: the
            # atomic statement binds it against the digest stored at
            # issue time, so a hand-built receipt cannot attest a text
            # (or a source) the receipt never delivered.
            out.append({"uuid": uuid, "type": kind, "group_id": group_id,
                        "text": text, "sha256": sha(text)})
        return out


def sha(text: str) -> str:
    plain = _plain_str(text, MAX_TEXT_CHARS)
    if plain is None:
        raise ValueError("sha() needs bounded str text")
    return hashlib.sha256(plain.encode("utf-8")).hexdigest()


def delivered_text(summary, content, name) -> str:
    """The text search_knowledge delivers for a record: summary, else content, else name.

    Mirrors the Cypher CASE in SOURCES_STILL_HOLD exactly (first value that is neither
    NULL nor ''), so a non-string stored value is picked here too instead of silently
    falling through to the next field and disagreeing with the atomic re-check.

    Only a string is delivered text: a hostile object's __str__ used to raise
    (leaking its message) or allocate megabytes, an EqStr summary compared
    equal to '' and was skipped, and a list rendered as its repr. A non-string
    scalar is not rendered either: summary changed from the issued "0" to the
    int 0 used to verify here (digest of "0") yet could never pass the atomic
    re-check, where Cypher ``0 = '0'`` is false — verified, then stranded at
    write time. Anything non-string yields '' — its digest cannot match an
    issued receipt, so verify refuses honestly as source_changed at once."""
    for value in (summary, content, name):
        if value is None:
            continue
        if _isinstance_safe(value, str):
            plain = _plain_str(value, MAX_TEXT_CHARS)
            if plain is None:
                return ""
            if plain == "":
                continue
            # Invisible-only summary/content/name was picked by the Cypher
            # CASE too: return "" (digest cannot match), never fall through
            # to a later field the atomic re-check would not pick.
            return plain if _has_visible_text(plain) else ""
        return ""
    return ""


async def _rows(graphiti, cypher: str, max_rows: int, _timeout: float | None = None,
                **params) -> list[dict] | None:
    """Bounded plain rows, or None when the driver answer cannot be trusted:
    more rows than the statement can legitimately return, a non-mapping
    record, or a records stream that dies mid-iteration (its message is not
    leaked). An endless records stream used to be materialised whole, and a
    hung driver hung issue/verify/merge with it: the query is bounded like
    every other driver call in core, and a timeout is an untrustworthy
    answer (None), never a forged success."""
    # Sync driver surface first, separately: graphiti.driver /
    # execute_query are evaluated before bounded_await sees a
    # coroutine, so a descriptor/call raising forged
    # KeyboardInterrupt/SystemExit/custom BaseException (or a forged
    # CancelledError masquerading as outer cancellation) escaped
    # verbatim with its secret-bearing message (2026-12-17 probe,
    # same mirror as authorship). No await point here, so no
    # genuine cancellation can be delivered or swallowed.
    try:
        awaitable = graphiti.driver.execute_query(cypher, **params)
    except BaseException:
        return None
    try:
        # bounded_await, not wait_for: a driver swallowing CancelledError
        # hung wait_for forever, and one returning after swallowing it
        # had its forged rows attested (2026-12-16 probe).
        result = await bounded_await(
            awaitable,
            timeout=_DRIVER_TIMEOUT_SECONDS if _timeout is None else _timeout)
    except asyncio.CancelledError:
        raise
    except BaseException:
        # Raw driver errors leaked bolt URIs/credentials and forged
        # log lines verbatim (2026-12-16 probe); recall _execute
        # already sanitises the same path. Untrustworthy = None.
        return None
    try:
        records = result.records
    except BaseException:
        # records property is caller code, sync after the await:
        # forged BaseException/CancelledError escaped verbatim
        # (2026-12-17 probe).
        return None
    try:
        records_bad = records is None or _isinstance_safe(records, (str, bytes, dict))
        records_is_list = _isinstance_safe(records, list)
        records_is_tuple = _isinstance_safe(records, tuple)
        records_is_set = _isinstance_safe(records, set)
        records_is_frozenset = _isinstance_safe(records, frozenset)
    except BaseException:
        # Hostile __class__ on the records container itself: refuse,
        # never fall through to its generic __iter__ (2026-12-17).
        return None
    if records_bad:
        return None
    # A list/tuple subclass __iter__ invented a receipt row over
    # empty storage (2026-12-16 probe); read the stored container
    # via the base class, as recall_telemetry._bounded_records does.
    if records_is_list:
        records = list.__iter__(records)
    elif records_is_tuple:
        records = tuple.__iter__(records)
    elif records_is_set or records_is_frozenset:
        # Set subclass __iter__ invented a receipt row over empty
        # storage and verify passed on a nonexistent receipt.
        records = (set.__iter__(records) if records_is_set
                   else frozenset.__iter__(records))
    else:
        # Generic stream arm: real-type classification no longer
        # consults __class__, so a container whose __class__ raises
        # or lies (spoofed list with an inventing __iter__) would
        # fall through here and attest invented rows. The claim
        # must be readable and equal the real type; an honest
        # generator/custom stream satisfies both.
        try:
            claimed = records.__class__
        except BaseException:
            return None
        if claimed is not type(records):
            return None
    try:
        iterator = iter(records)
    except BaseException:
        return None
    rows: list[dict] = []
    try:
        for record in islice(iterator, max_rows + 1):
            row = _plain_row(record)
            if row is None:
                return None
            rows.append(row)
    except BaseException:
        # Records stream __next__ is caller code: forged
        # BaseException mid-stream escaped verbatim (2026-12-17).
        return None
    if len(rows) > max_rows:
        return None
    return rows


async def issue_read_receipt(graphiti, *, user_id: str, tool: str, items: list[dict]) -> dict | None:
    """Persist what was delivered. ``items``: {"type","uuid","group_id","raw_text"}. None if nothing to attest.

    A receipt without an owner attests nothing (any empty-owner caller could present it),
    and one uuid attests one delivered text: duplicates keep the first delivery instead of
    letting a later entry silently replace what the client was shown first.

    Partial attestation is explicit, never silent: unusable, duplicate or
    over-cap items are counted and the result carries ``partial=True`` with
    ``attested_sources``/``requested_sources`` (also stored on the receipt),
    so a caller cannot mistake a subset receipt for coverage of everything
    it delivered. A list/tuple subclass ``__iter__`` must not invent items
    over empty storage: the stored container is read via the base class."""
    owner, tool_name = _clean_id(user_id), _clean_id(tool)
    if owner is None or tool_name is None:
        return None
    items_is_list = _isinstance_safe(items, list)
    if not items_is_list and not _isinstance_safe(items, tuple):
        return None
    sources: list[dict] = []
    seen: set[str] = set()
    scanned = 0
    dropped = 0
    iterator = list.__iter__(items) if items_is_list else tuple.__iter__(items)
    # Bounded scan: an endless list subclass of invalid items used to hang
    # issue forever (the loop only stopped once 50 sources were collected).
    # Each item is snapshotted plain once — a lying dict get() used to pass
    # the type check and then crash on i["type"], and subclass strings are
    # rebuilt so the stored digest is of the text actually delivered.
    while scanned <= _MAX_SCANNED:
        try:
            item = next(iterator)
        except StopIteration:
            break
        except Exception:
            return None
        scanned += 1
        if scanned > _MAX_SCANNED:
            return None
        if len(sources) >= MAX_SOURCES:
            dropped += 1  # over-cap: counted, receipt is explicitly partial
            continue
        if not _isinstance_safe(item, dict):
            dropped += 1
            continue
        snap = _plain_row(item)
        if snap is None:
            dropped += 1
            continue
        kind = _plain_str(snap.get("type"), 16)
        uuid = _clean_id(snap.get("uuid"))
        raw_text = _plain_str(snap.get("raw_text"), MAX_TEXT_CHARS)
        group_raw = snap.get("group_id")
        group_id = None if group_raw is None else _clean_id(group_raw)
        if (kind not in _KIND or uuid is None
                or _identity_key(uuid) in seen
                or not raw_text or not _has_visible_text(raw_text)
                or (group_raw is not None and group_id is None)):
            dropped += 1
            continue
        try:
            digest = sha(raw_text)
        except (TypeError, ValueError, UnicodeEncodeError):
            dropped += 1
            continue
        seen.add(_identity_key(uuid))
        sources.append({"type": _KIND[kind], "uuid": uuid, "group_id": group_id, "sha256": digest})
    if not sources:
        return None
    receipt_id = uuid4().hex + uuid4().hex
    now = datetime.now(timezone.utc)
    expires = now + timedelta(seconds=RECEIPT_TTL_SECONDS)
    # Parallel plain lists beside the JSON: Cypher cannot parse the JSON,
    # and the atomic re-check must bind every claimed source to THIS
    # receipt (uuid+type+group+delivered-text digest), not merely to a
    # valid receipt of the same owner. '' is the null-group sentinel:
    # a clean group id is never empty.
    rows = await _rows(graphiti, LOCK_ERASURE_CONTROL + """
        CREATE (r:FractalReadReceipt {receipt_id:$id, user_id:$u, tool:$tool, sources:$sources,
                                      partial:$partial, requested_sources:$requested_sources,
                                      source_ids:$source_ids, source_types:$source_types,
                                      source_groups:$source_groups, source_sha256s:$source_sha256s,
                                      revision:coalesce(gate.revision,0), issued_at:datetime($now),
                                      expires_at:datetime($exp)})
        RETURN r.revision AS revision""", 1, id=receipt_id, u=owner, tool=tool_name, now=now.isoformat(),
        exp=expires.isoformat(), sources=json.dumps(sources, sort_keys=True),
        partial=dropped > 0, requested_sources=scanned,
        source_ids=[s["uuid"] for s in sources],
        source_types=[s["type"] for s in sources],
        source_groups=[s["group_id"] or "" for s in sources],
        source_sha256s=[s["sha256"] for s in sources])
    revision = _exact_revision(rows[0].get("revision")) if rows and len(rows) == 1 else None
    if revision is None:
        # The CREATE may have landed while its answer was untrustworthy
        # (garbage revision, timeout, malformed rows): returning None
        # used to leave an orphan receipt node behind (2026-12-16
        # probe). Delete by the random id+owner, bounded and quiet —
        # the id was never handed out, so nothing legitimate can be
        # using it. A create landing only after this delete (abandoned
        # timed-out call) still expires inside its bounded window.
        await _rows(graphiti,
                    "MATCH (r:FractalReadReceipt {receipt_id:$id, user_id:$u}) "
                    "DELETE r RETURN count(r) AS n",
                    1, _timeout=_CLEANUP_TIMEOUT_SECONDS, id=receipt_id, u=owner)
        return None  # stored but unattestable: no receipt beats a forged revision
    return {"receipt_id": receipt_id, "expires_at": expires.isoformat(), "revision": revision,
            "partial": dropped > 0, "attested_sources": len(sources),
            "requested_sources": scanned,
            "sources": [{"type": s["type"], "uuid": s["uuid"], "group_id": s["group_id"]} for s in sources]}


async def verify_read_receipt(graphiti, *, user_id: str, receipt_id: str, source_ids: list[str],
                              _source_claim_token: str | None = None) -> VerifiedReceipt:
    owner, receipt = _clean_id(user_id), _clean_id(receipt_id)
    claim_token = None if _source_claim_token is None else _clean_id(_source_claim_token)
    # Bounded plain scan of source_ids: a list subclass with lying __len__/
    # __iter__ used to hang verify, smuggle duplicates past the set check,
    # or invent ids over empty storage — read the stored list via the
    # base class, never the subclass iterator.
    ids: list[str] = []
    if _isinstance_safe(source_ids, list):
        try:
            for raw_id in islice(list.__iter__(source_ids), MAX_SOURCES + 1):
                clean = _clean_id(raw_id)
                if clean is None:
                    ids = []
                    break
                ids.append(clean)
        except Exception:
            ids = []
    if (owner is None or receipt is None or not ids or len(ids) > MAX_SOURCES
            or len({_identity_key(i) for i in ids}) != len(ids)
            or (_source_claim_token is not None and not claim_token)):
        raise ReadReceiptRejected("bad_request", "receipt_id and a non-empty list of distinct source ids are required")
    rows = await _rows(graphiti, "MATCH (r:FractalReadReceipt {receipt_id:$id}) RETURN r.user_id AS u, r.sources AS s, "
                                 "r.revision AS rev, (r.expires_at IS NULL OR r.expires_at <= datetime()) AS expired, "
                                 "toString(r.issued_at) AS issued_at, toString(r.expires_at) AS expires_at", 1, id=receipt)
    if not rows or len(rows) != 1:
        raise ReadReceiptRejected("unknown_receipt")
    r = rows[0]
    if _clean_id(r.get("u")) != owner:
        raise ReadReceiptRejected("receipt_not_applicable", "issued to another owner")
    if type(r.get("expired")) is not bool:
        # NULL/garbage expiry used to read as "not expired" (fail-open) or
        # crash with KeyError; an untrustworthy row is malformed, period.
        raise ReadReceiptRejected("receipt_malformed", "bad expiry")
    if r["expired"]:
        raise ReadReceiptRejected("receipt_expired")
    window = _receipt_window_state(r, datetime.now(timezone.utc))
    if window == "expired":
        raise ReadReceiptRejected("receipt_expired")
    if window != "ok":
        raise ReadReceiptRejected("receipt_malformed", "bad receipt window")
    issued = _parse_issued_sources(r.get("s"))
    revision = _exact_revision(r.get("rev"))
    if revision is None:
        raise ReadReceiptRejected("receipt_malformed", "bad revision")
    # One batched lookup per label instead of one round trip per source (50 sources
    # cost 51 queries before). Both labels are always read: a uuid living as both an
    # Episodic and an Entity can never pass SOURCES_STILL_HOLD (total count must be 1),
    # so it is refused here as missing rather than verified and stranded at write time.
    found: dict[str, list[dict]] = {}
    for label in ("Episodic", "Entity"):
        node_rows = await _rows(
                graphiti,
                f"MATCH (n:{label}) WHERE n.uuid IN $uuids RETURN n.uuid AS uuid, '{label}' AS type, "
                f"n.group_id AS g, n.summary AS s, n.content AS c, n.name AS name, "
                f"({visible_node('n', source_claim=True)}) AS visible",
                1000, uuids=list(ids), source_claim_token=claim_token)
        if node_rows is None:
            raise ReadReceiptRejected("source_missing", "unbounded or malformed source rows")
        for node in node_rows:
            node_uuid = _clean_id(node.get("uuid"))
            if node_uuid is not None:
                found.setdefault(node_uuid, []).append(node)
    verified = []
    for uuid in ids:
        src = issued.get(uuid)
        if src is None:
            raise ReadReceiptRejected("source_not_in_receipt", uuid)
        nodes = found.get(uuid, [])
        node_group = None if not nodes or nodes[0].get("g") is None else _clean_id(nodes[0].get("g"))
        if (len(nodes) != 1 or _plain_str(nodes[0].get("type"), 16) != src["type"]
                or node_group != src["group_id"]
                or (nodes[0].get("g") is not None and node_group is None)):
            raise ReadReceiptRejected("source_missing", uuid)
        if nodes[0].get("visible") is not True:
            raise ReadReceiptRejected("source_not_visible", uuid)
        text = delivered_text(nodes[0].get("s"), nodes[0].get("c"), nodes[0].get("name"))
        try:
            digest = sha(text)
        except (TypeError, ValueError, UnicodeEncodeError):
            raise ReadReceiptRejected("source_changed", uuid) from None
        if digest != src["sha256"]:
            raise ReadReceiptRejected("source_changed", uuid)
        verified.append({"type": src["type"], "uuid": uuid, "group_id": src["group_id"], "text": text})
    return VerifiedReceipt(receipt, revision, tuple(verified), tuple(ids))


def _parse_issued_sources(raw) -> dict[str, dict]:
    """The stored source list, strictly: anything unparseable or ambiguous is a refusal,
    never a raw JSON/Type/Key error escaping to the write boundary."""
    # Size cap before parsing (a multi-MB padded entry used to be parsed
    # whole), duplicate JSON keys refused instead of last-wins silently
    # rewriting the attested type, and entries carry exactly the issued
    # fields — extra padding is not part of any receipt we issued.
    plain_raw = _plain_str(raw, _MAX_STORED_SOURCES_CHARS)

    def _no_dup_keys(pairs):
        obj = {}
        for key, val in pairs:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = val
        return obj

    def _no_constants(name):
        # NaN/Infinity are not JSON (probe 2026-12-17 parity).
        raise ValueError("non-JSON constant in stored sources")

    try:
        parsed = json.loads(plain_raw, object_pairs_hook=_no_dup_keys,
                            parse_constant=_no_constants,
                            parse_float=strict_json_float) if plain_raw is not None else None
    except (ValueError, RecursionError):
        parsed = None
    if not isinstance(parsed, list) or len(parsed) > MAX_SOURCES:
        raise ReadReceiptRejected("receipt_malformed", "sources are not a bounded list")
    issued: dict[str, dict] = {}
    issued_keys: set[str] = set()
    for s in parsed:
        if not isinstance(s, dict) or set(s) != {"type", "uuid", "group_id", "sha256"}:
            raise ReadReceiptRejected("receipt_malformed", "bad source entry")
        uuid = _clean_id(s.get("uuid"))
        group_id = None if s.get("group_id") is None else _clean_id(s.get("group_id"))
        digest = _plain_str(s.get("sha256"), 64)
        if (s.get("type") not in ("Episodic", "Entity") or uuid is None
                or (s.get("group_id") is not None and group_id is None)
                or digest is None or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ReadReceiptRejected("receipt_malformed", "bad source entry")
        if _identity_key(uuid) in issued_keys:
            raise ReadReceiptRejected("receipt_malformed", "duplicate source uuid")
        issued_keys.add(_identity_key(uuid))
        issued[uuid] = {"type": s["type"], "uuid": uuid, "group_id": group_id, "sha256": digest}
    return issued


# Cypher fragment used by atomic statements: every source still exists once, is visible and has the verified text.
# Group equality is null-safe: a source with no group is issued and verifies
# in Python, but Cypher ``null = null`` is null, so plain equality stranded
# every group-less source at write time.
# Membership is bound here, not only in verify_read_receipt: a hand-built
# VerifiedReceipt naming any existing visible source beside ANY valid
# receipt of the owner used to pass this statement, forging lineage to a
# source never delivered. Every check must match one issued entry
# (uuid+type+group+sha256 of the delivered text; chk.sha256 is computed
# in Python from chk.text, never caller-supplied), checks must be
# distinct, and a receipt without the parallel lists (issued before this
# binding, TTL 1h) fails closed instead of attesting membership it
# cannot prove. The window is bounded here too (TTL+skew, issue not in
# the future): verify_read_receipt checks it in Python, but a receipt
# tampered between verify and this statement must not attest forever.
SOURCES_STILL_HOLD = """
    ($source_receipt_id IS NULL AND size($source_checks) = 0) OR (
      $source_receipt_id IS NOT NULL AND size($source_checks) > 0
      AND COUNT { MATCH (:FractalReadReceipt {receipt_id:$source_receipt_id}) } = 1
      AND EXISTS { MATCH (fz_rr:FractalReadReceipt {receipt_id:$source_receipt_id})
                   WHERE fz_rr.user_id=$source_receipt_user AND fz_rr.expires_at > datetime()
                     AND fz_rr.issued_at IS NOT NULL
                     AND fz_rr.expires_at <= fz_rr.issued_at + duration('PT1H5M')
                     AND fz_rr.issued_at <= datetime() + duration('PT5M')
                     AND fz_rr.source_ids IS NOT NULL AND fz_rr.source_types IS NOT NULL
                     AND fz_rr.source_groups IS NOT NULL AND fz_rr.source_sha256s IS NOT NULL
                     AND size(fz_rr.source_ids) >= size($source_checks)
                     AND size(fz_rr.source_ids) <= 50
                     AND size(fz_rr.source_types) = size(fz_rr.source_ids)
                     AND size(fz_rr.source_groups) = size(fz_rr.source_ids)
                     AND size(fz_rr.source_sha256s) = size(fz_rr.source_ids)
                     AND ALL(chk IN $source_checks WHERE
                           size([c2 IN $source_checks WHERE c2.uuid = chk.uuid]) = 1
                           AND ANY(i IN range(0, size(fz_rr.source_ids) - 1) WHERE
                                 fz_rr.source_ids[i] = chk.uuid
                                 AND fz_rr.source_types[i] = chk.type
                                 AND fz_rr.source_groups[i] = coalesce(chk.group_id, '')
                                 AND fz_rr.source_sha256s[i] = chk.sha256)) }
      AND size([chk IN $source_checks WHERE
        COUNT { MATCH (fz_s) WHERE fz_s.uuid = chk.uuid
                  AND (fz_s.group_id = chk.group_id
                       OR (fz_s.group_id IS NULL AND chk.group_id IS NULL))
                  AND ((chk.type='Episodic' AND fz_s:Episodic) OR (chk.type='Entity' AND fz_s:Entity))
                  AND """ + visible_node("fz_s", source_claim=True) + """ AND
                  (CASE WHEN coalesce(fz_s.summary,'') <> '' THEN fz_s.summary
                        WHEN coalesce(fz_s.content,'') <> '' THEN fz_s.content
                        ELSE coalesce(fz_s.name,'') END) = chk.text } = 1
        AND COUNT { MATCH (fz_s2) WHERE fz_s2.uuid = chk.uuid AND (fz_s2:Episodic OR fz_s2:Entity) } = 1
    ]) = size($source_checks))
"""


async def merge_lineage_into_existing(graphiti, *, group_id: str, fingerprint: str, content: str,
                                      receipt: VerifiedReceipt, user_id: str) -> bool:
    """A repeat or deduplicated derived write: the already stored derived episode keeps and extends its links.

    Only an existing episode that is itself ``agent_derived`` takes the sources (monotonic union, same exact content,
    sources re-verified in the same statement). An owner-authored episode with the same text is an independent source
    and is left untouched.

    The receipt is re-validated here, not trusted: a hand-built/forged
    VerifiedReceipt (or a subclass overriding checks()) must not attach
    lineage, and EqInt(0) == 1 used to report a merge that never happened."""
    owner, group, fp = _clean_id(user_id), _clean_id(group_id), _clean_id(fingerprint)
    plain_content = _plain_str(content, MAX_TEXT_CHARS)
    if (owner is None or group is None or fp is None or plain_content is None
            or not _has_visible_text(plain_content)
            or not _isinstance_safe(receipt, VerifiedReceipt)):
        return False
    try:
        receipt_id = _clean_id(receipt.receipt_id)
        revision_ok = _exact_revision(receipt.revision) is not None
        # Snapshot once (property TOCTOU: len check saw ("s1",),
        # iteration yielded 200k ids; cap was checked after an O(n^2)
        # dedupe, 10k legit ids took 1.13s to refuse).
        source_ids = receipt.source_ids
    except BaseException:
        # Subclass properties are caller code; forged BaseException
        # escaped with its message (2026-12-17 probe). Sync reads,
        # no genuine cancellation to swallow.
        return False
    if receipt_id is None or not revision_ok:
        return False
    if type(source_ids) not in (tuple, list) or len(source_ids) > _MAX_SCANNED:
        return False
    ids: list[str] = []
    seen_ids: set[str] = set()
    for raw_id in source_ids:
        clean = _clean_id(raw_id)
        if clean is None:
            return False
        if _identity_key(clean) not in seen_ids:
            seen_ids.add(_identity_key(clean))
            ids.append(clean)
            if len(ids) > MAX_SOURCES:
                return False
    if not ids:
        return False
    try:
        checks = VerifiedReceipt.checks(receipt)  # unbound: no subclass override
    except BaseException:
        return False
    if [c["uuid"] for c in checks] != ids:
        return False
    rows = await _rows(graphiti, LOCK_ERASURE_CONTROL + """
        MATCH (e:Episodic {group_id:$g, fingerprint:$fp})
        WHERE e.origin_class = 'agent_derived' AND e.content = $content
          AND EXISTS { MATCH (e)-[:STORED_FOR]->(:User {user_id:$owner}) }
          AND """ + visible_node("e") + """ AND (""" + SOURCES_STILL_HOLD + """)
        WITH collect(e) AS matches WHERE size(matches)=1
        WITH matches[0] AS e
        SET e.recall_source_ids = [x IN coalesce(e.recall_source_ids,[]) WHERE NOT x IN $ids] + $ids,
            e.recall_derived = true
        RETURN count(e) AS n""", 1, g=group, fp=fp, content=plain_content,
        ids=ids,
        source_checks=checks, source_receipt_id=receipt_id,
        source_receipt_user=owner, source_claim_token=None, owner=owner)
    n = rows[0].get("n") if rows and len(rows) == 1 else None
    return type(n) is int and n == 1
