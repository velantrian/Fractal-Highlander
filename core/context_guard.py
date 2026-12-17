"""Bounded context receipts and recall-derived turn metadata.

These helpers make memory use observable without creating a second memory,
retrieval, evidence, or truth authority. A receipt describes context exposure;
it is not evidence. Recall-derived metadata prevents model repetition from being
mistaken for an independent confirmation signal.
"""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import math
import re
import unicodedata

from core.driver_bounds import bounded_await
from core.recall_telemetry import query_fingerprint
from core.text_utils import (
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    fold_seen_lookalikes,
    has_identifier_dot_lookalike,
    is_mixed_script_identifier,
)
from core.types import (
    MAX_CONTEXT_RECEIPT_REASON_CHARS,
    REASON_TRUNCATED_MARKER,
    ContextReceipt,
    ContextResult,
)

MAX_RECEIPT_SOURCE_IDS = 10_000
_PERSIST_TIMEOUT_SECONDS = 30.0
_MAX_TOKEN_BOUND = 10**9
_MAX_SOURCE_COUNT = 10**12
_MAX_SOURCE_ID_CHARS = 512
_MAX_SOURCE_COUNT_KEYS = 256
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EMPTY_CONTEXT_SHA256 = hashlib.sha256(b"").hexdigest()
# Cyrillic look-alikes of the Latin letters in OK/SUCCESS: a status spelled
# with them reads as healthy but is a different token, so the failed-scope
# downgrade must compare the folded spelling, not the raw one.
_STATUS_FOLD = str.maketrans({
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K",
    "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
    "\u0421": "C", "\u0422": "T", "\u0425": "X",
    # Glyphs the central seen-lookalike fold does not map: Greek lunate
    # sigma reads as C, Coptic kappa as K, Cherokee O as O (2026-12-16).
    "\u03f9": "C", "\u2c94": "K", "\u13be": "O",
})
_HEALTHY_STATUSES = {"OK", "SUCCESS", "SUCCEEDED", "HEALTHY"}


def _real_isinstance(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped the
    # fail-soft receipt verbatim with its secret, and a spoofed
    # __class__ crashed the unbound base reads with raw TypeError
    # (2026-12-17 probe: 74/100 across status/reason/mode/text/ids/
    # failed_scopes/sources/counts/records). Real-type classification
    # never consults __class__: real subclasses still read via the
    # base class, anything else is honestly "not that type".
    return issubclass(type(value), types)


def _plain(value, max_chars: int) -> str | None:
    """Exact str rebuilt without subclass hooks, or None. A str subclass
    with lying strip/upper/translate/__str__ must not attest a status,
    id or scope it does not actually hold (2026-12-15)."""
    if not _real_isinstance(value, str) or str.__len__(value) > max_chars:
        return None
    if type(value) is str:
        return value
    return str.encode(value, "utf-8", "surrogatepass").decode(
        "utf-8", "surrogatepass")


def _safe_attr(obj, name: str, default=None):
    """Mutated/raising attribute reads attest nothing, never crash the
    receipt or leak the exception message into the fail-soft path."""
    try:
        return getattr(obj, name, default)
    except BaseException:  # noqa: BLE001 - sync surface, no await point:
        # a property raising a BaseException subclass must not crash
        # the fail-soft receipt either (mirror of derived_graph).
        return default


def _plain_iter(values):
    """Unbound iterators: a list/tuple/dict subclass cannot inject hooks
    that forge or hide the attested entries."""
    if _real_isinstance(values, list):
        return list.__iter__(values)
    if _real_isinstance(values, tuple):
        return tuple.__iter__(values)
    if _real_isinstance(values, dict):
        return dict.__iter__(values)
    return iter(values)


# Blank glyphs render as nothing but are not whitespace to strip():
# "personal\u2800" beside "personal" is a parallel partition.
# Egyptian full/half blank (U+13441/U+13442, Lo) and the musical null
# notehead (U+1D159, So) render as nothing too: "OK"+blank over a real
# failed scope must fold to OK and downgrade, never attest healthy
# (2026-12-16, same set as the sibling hardening passes).
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
# Mc-category viramas / musical stems render as nothing on a Latin base
# but are not Me/Mn: "personal" + virama is a parallel partition that
# reads as the real scope (same set as the sibling hardening passes).
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils
# Path/bracket/box/colon twins (same set as core.types): a receipt
# attesting source id "ep<U+2044>1" or failed scope
# "personal<U+3010>x<U+3011>" claimed exposure/failure of an identity
# chat_persistence and erasure refuse downstream (2026-12-16).
# Fail-soft here: twin ids drop, twin scopes degrade to "unknown".
_LABEL_TWINS = (IDENTIFIER_PATH_BRACKET_LOOKALIKES
                | MODEL_SEPARATOR_BOX_LOOKALIKES
                | IDENTIFIER_COLON_LOOKALIKES
                # Dash/underscore/apostrophe twins (central registry):
                # "ep<U+2010>1" attested beside honest "ep-1" as a
                # parallel source identity (2026-12-16 probe).
                | IDENTIFIER_SEPARATOR_LOOKALIKES
                | frozenset("/\\[]"))


def _is_twin_spelling(item: str) -> bool:
    """NFKC-unstable / variation-selector / enclosing-mark / blank-glyph /
    private-use / noncharacter / mixed-script spelling, or no visible
    base: renders as another id or as nothing, so attesting it mints a
    parallel identity beside the real one (same policy as erasure_scope
    and the strict types boundary, which refuses these outright)."""
    if unicodedata.normalize("NFKC", item) != item:
        return True
    # Visible base means a letter, digit or So symbol: a bare "$"/"€"
    # (Sc) or "..."/"!!!" (Po) attested here mints a phantom id/scope
    # with nothing to render as an identity ("$100", "☀" stay legal).
    if not any(unicodedata.category(ch)[0] in "LN"
               or unicodedata.category(ch) == "So" for ch in item):
        return True
    if any("\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef"
           or ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS
           or ch in _LABEL_TWINS
           or unicodedata.category(ch) in ("Me", "Co", "Cn")
           or (unicodedata.category(ch) == "Zs" and ch != " ")
           for ch in item):
        return True
    # Dot twins outside native orthography: "ep<U+00B7>1" beside "ep.1".
    if has_identifier_dot_lookalike(item):
        return True
    return is_mixed_script_identifier(item)


def _inert_id(value) -> str | None:
    """One exact source/episode id, or None: bounded, no whitespace or
    invisible characters, never cleaned into a different identity.
    Padding is refused, not stripped: " abc " attested as "abc" would
    claim exposure of an id that was never rendered in that form, and
    fullwidth/NFD/variation-selector twins are parallel identities."""
    plain = _plain(value, 4096)
    if plain is None or not plain or len(plain) > _MAX_SOURCE_ID_CHARS:
        return None
    if any(ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp")
           for ch in plain):
        return None
    if _is_twin_spelling(plain):
        return None
    return plain


def _inert_token(value, fallback: str, *, upper: bool = False) -> str:
    """Status/mode token for the receipt, or the honest fallback: a
    dirty/overlong/twin token must neither crash the fail-soft receipt
    at the types boundary nor attest a healthy-looking spelling the
    failed-scope downgrade cannot recognise (fullwidth OK)."""
    plain = _plain(value, 4096)
    if plain is None:
        return fallback
    item = plain.strip()
    if upper:
        item = item.upper()
    # Status/mode vocabulary is ASCII at the types boundary: a
    # non-ASCII token ("Готово", "succès", Cyrillic "ОК") must fall
    # back here, never crash the fail-soft receipt there (2026-12-16).
    if (not item or len(item) > 64 or not item.isascii()
            or any(ch.isspace() or unicodedata.category(ch)
                   in ("Cc", "Cf", "Cs", "Zl", "Zp") for ch in item)
            or _is_twin_spelling(item)):
        return fallback
    return item


def _context_digest(text: str) -> str:
    """sha256 of the exact rendered text, hashed in bounded chunks so a
    huge context is not copied whole by encode(); lone surrogates hash
    as U+FFFD, matching the previous whole-text behaviour."""
    digest = hashlib.sha256()
    for start in range(0, len(text), 65_536):
        chunk = text[start:start + 65_536]
        digest.update(chunk.encode("utf-8", "replace"))
    return digest.hexdigest()


def _safe_token_bound(value) -> int:
    """Unreadable token bound attests 0: bool is not 1, inf must not
    OverflowError the receipt, huge ints are noise (2026-12-15)."""
    # Exact types only: an int/float subclass can lie through __int__
    # (stored 0 attesting a 10**9 bound) or comparisons.
    if type(value) not in (int, float):
        return 0
    if type(value) is float and not math.isfinite(value):
        return 0
    return min(max(0, int(value)), _MAX_TOKEN_BOUND)


def _fold_healthy(plain_status: str) -> str:
    """Healthy-status spelling with invisible/combining decoration
    removed: "OK" + blank glyph / variation selector / Mc-virama /
    Mn / Me mark reads as healthy, so over a real failure it must
    downgrade like "OK", not slip past as merely UNKNOWN."""
    # NFD after NFKC: "K" + combining acute precomposes to "Ḱ", which
    # must still fold to the "K" it reads as.
    # Punctuation/symbol/format decoration is dropped too: "OK.",
    # "(OK)", "_OK_", "O.K." and "OK<ZWSP>" read as healthy to a
    # human, so over a real failure (or on an empty degraded
    # context) they must downgrade like "OK", never attest as a
    # merely-unknown healthy-looking token (2026-12-17 probe).
    # Only letters/digits survive; "NOT-OK" folds to "NOTOK" and
    # "OKAY"/"OK2" stay distinct, so honest statuses are untouched.
    return fold_seen_lookalikes("".join(
        ch for ch in unicodedata.normalize(
            "NFD", unicodedata.normalize(
                "NFKC", plain_status.strip().upper().translate(_STATUS_FOLD)))
        if unicodedata.category(ch)[0] in "LN"
        and ch not in _BLANK_GLYPHS and ch not in _MC_VIRAMAS
    )).translate(_STATUS_FOLD)


_TRUNCATION_MARKER = "[Контекст обрезан по лимиту]"
# Latin letters that read as the Cyrillic letters of the marker, plus
# bracket look-alikes: a marker spelled with them is still the producer
# marker to a human reader, so truncated must attest it (2026-12-16).
_MARKER_FOLD = str.maketrans({
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х",
    "y": "у", "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н",
    "K": "К", "M": "М", "O": "О", "P": "Р", "T": "Т", "X": "Х",
    "【": "[", "】": "]", "［": "[", "］": "]",
})


def _is_truncated(text: str) -> bool:
    # Only the tail can carry the producer marker; folding a bounded
    # tail keeps huge contexts cheap and a quoted marker inside the
    # remembered text stays content, not truncation.
    tail = text[-256:].rstrip().translate(_MARKER_FOLD)
    tail = re.sub(r"\s+\]$", "]", tail)
    return tail.endswith(_TRUNCATION_MARKER)


_MAX_FAILED_SCOPE_SCAN = 8192


def _clean_failed_scopes(value) -> list[str]:
    """Mutated failed_scopes: a bare string is one scope, never its
    characters; count/length bounded. Fail closed: dirty padding must
    not hide a real failed scope behind the scan cap, and a reported
    failure that cannot be named cleanly still degrades the receipt
    as "unknown" instead of attesting a healthy OK."""
    if _real_isinstance(value, str):
        value = [value]
    if not _real_isinstance(value, (list, tuple)):
        return [] if value is None else ["unknown"]
    cleaned: list[str] = []
    seen: set[str] = set()
    unnamed_failure = False
    scanned = 0
    for raw in _plain_iter(value):
        scanned += 1
        if scanned > _MAX_FAILED_SCOPE_SCAN:
            unnamed_failure = True
            break
        plain = _plain(raw, 4096)
        item = plain.strip() if plain is not None else ""
        if item and len(item) <= 64 and not any(
            unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp")
            for ch in item
        ) and not _is_twin_spelling(item):
            if item not in seen and len(cleaned) < 32:
                seen.add(item)
                cleaned.append(item)
            elif item not in seen:
                # Over the naming cap: the failure is real but unnamed,
                # never silently dropped beside a clean-looking reason.
                unnamed_failure = True
        elif plain is None or item:
            # Something was reported as failed but cannot be named
            # (dirty/overlong/non-string): not evidence of health.
            # A blank string reports nothing and is ignored.
            unnamed_failure = True
    if unnamed_failure and "unknown" not in seen:
        cleaned.append("unknown")
    return cleaned


def _failed_scopes_part(scopes: list[str], max_len: int) -> str:
    """Name as many failed scopes as fit; omission is counted, never
    a silent tail-cut mid-name (32 scopes x 64 chars overflow the
    2000-char receipt reason on their own, 2026-12-16 probe)."""
    full = "failed scopes: " + ", ".join(scopes)
    if len(full) <= max_len:
        return full
    named: list[str] = []
    for index, scope in enumerate(scopes):
        remaining = len(scopes) - index - 1
        suffix = f"; +{remaining} more failed scopes not named"
        candidate = "failed scopes: " + ", ".join([*named, scope])
        if len(candidate) + len(suffix) > max_len:
            break
        named.append(scope)
    omitted = len(scopes) - len(named)
    if not named:
        return f"failed scopes: +{omitted} more failed scopes not named"
    return ("failed scopes: " + ", ".join(named)
            + f"; +{omitted} more failed scopes not named")


def _assemble_reason(caller: str, caller_truncated: bool,
                     failed_scopes: list[str],
                     counts_truncated: bool,
                     counts_scan_truncated: bool = False) -> str:
    """Provenance first, caller text second (2026-12-16 probe): the
    receipt cap used to tail-cut the appended failed-scopes / counts
    suffixes behind a long caller reason, attesting a clean-looking
    partial. Short caller reasons (<=200 chars) keep their space;
    longer ones yield to provenance and are cut with a marker."""
    cap = MAX_CONTEXT_RECEIPT_REASON_CHARS
    if len(caller) > 20_000:
        # Bounded scan, mirroring the types door: collapsing a 1M-char
        # reason costs milliseconds for a 2000-char output; readable
        # content past the head is named truncated, never vanished.
        if re.search(r"\S", caller, 20_000):
            caller_truncated = True
        caller = caller[:20_000]
    collapsed = " ".join(caller.split())
    counts_part = (
        f"source counts truncated at {_MAX_SOURCE_COUNT_KEYS} keys"
        if counts_truncated else
        "source counts scan truncated" if counts_scan_truncated else "")
    if collapsed or caller_truncated:
        reserve = max(min(len(collapsed), 200),
                      len(REASON_TRUNCATED_MARKER))
    else:
        reserve = 0
    parts: list[str] = []
    if failed_scopes:
        budget = cap - reserve - (2 if reserve else 0)
        if counts_part:
            budget -= len(counts_part) + 2
        parts.append(_failed_scopes_part(failed_scopes, budget))
    if counts_part:
        parts.append(counts_part)
    provenance = "; ".join(parts)
    if not collapsed and not caller_truncated:
        return provenance
    budget = cap - len(provenance) - (2 if provenance else 0)
    if not caller_truncated and len(collapsed) <= budget:
        caller_part = collapsed
    else:
        head = collapsed[:budget - len(REASON_TRUNCATED_MARKER) - 1].rstrip()
        caller_part = (f"{head} {REASON_TRUNCATED_MARKER}" if head
                       else REASON_TRUNCATED_MARKER)
    return f"{caller_part}; {provenance}" if provenance else caller_part


def build_context_receipt(
    *,
    query: str,
    context: ContextResult,
    requested_mode: str = "auto",
    effective_mode: str = "unknown",
    reason: str = "",
    status: str = "OK",
    max_tokens: int = 0,
    source_ids: list[str] | None = None,
) -> ContextReceipt:
    """Describe the exact rendered context text exposed to the model.

    Exact rendered source UUIDs are taken from ``ContextResult.source_ids`` by
    default. Callers may still supply an explicit list for compatibility, but the
    receipt never invents UUIDs that the formatter did not expose.
    """
    # Mutated-after-construction context must not crash the receipt:
    # non-str text attests empty, surrogates hash as U+FFFD.
    raw_text = _safe_attr(context, "text", "")
    if type(raw_text) is str:
        text = raw_text
    elif _real_isinstance(raw_text, str):
        # Subclass hooks (__len__/slice/__contains__) must not change
        # what the digest and truncated flag attest.
        text = str.encode(raw_text, "utf-8", "surrogatepass").decode(
            "utf-8", "surrogatepass")
    else:
        text = ""
    raw_ids = _safe_attr(context, "source_ids", []) if source_ids is None else source_ids
    if _real_isinstance(raw_ids, (str, bytes, dict)):
        # "abc" recorded per character / dict by keys would attest
        # source ids that were never exposed (2026-12-15).
        raise TypeError("source_ids must be a list of strings")
    # Bounded consumption: an endless generator must hit the receipt bound,
    # not hang list() forever (2026-12-15). Dirty ids (newline-forging,
    # overlong, whitespace look-alikes) are dropped, never attested and
    # never crash the receipt via the strict types boundary.
    try:
        raw_list = list(itertools.islice(
            _plain_iter(raw_ids if raw_ids is not None else []),
            MAX_RECEIPT_SOURCE_IDS + 1))
    except BaseException:  # noqa: BLE001 - sync surface, no await point:
        # a mutated non-iterable source_ids (int/object) or an
        # iterator raising mid-stream must not crash the fail-soft
        # receipt; unattested ids drop to none, never invented
        # (2026-12-17 probe). str/bytes/dict above still raise:
        # iterating those would attest ids never exposed.
        raw_list = []
    if len(raw_list) > MAX_RECEIPT_SOURCE_IDS:
        raise ValueError("source_ids exceeds receipt bound")
    normalized_ids = sorted(
        {item for item in (_inert_id(value) for value in raw_list) if item}
    )

    # Статус нормализуем: "ok" раньше обходил DEGRADED_PARTIAL при failed_scopes.
    # Plain copy first: a subclass __str__/upper/translate could attest
    # "OK" while hiding from the healthy-status downgrade below.
    plain_status = _plain(status, 4096)
    if plain_status is None or not plain_status.strip():
        # No status reported is not a healthy status: an empty/falsy
        # status attested OK over a failed recall (2026-12-16 probe).
        receipt_status = "UNKNOWN"
    else:
        # Dirty/overlong/twin status attests UNKNOWN, never crashes
        # the fail-soft receipt and never reads as healthy.
        receipt_status = _inert_token(plain_status, "UNKNOWN", upper=True)
    plain_reason = _plain(reason, 1_000_000)
    # An over-bound caller reason must not vanish silently beside the
    # provenance suffixes: it enters as a named truncation.
    reason_truncated = (
        plain_reason is None and _real_isinstance(reason, str)
        and str.__len__(reason) > 1_000_000)
    receipt_reason = plain_reason or ""
    # A failed_scopes attribute that raises on read is an unreadable
    # failure state, not a clean one: degrade as "unknown" (same
    # fail-closed rule as an unnamed reported failure). A merely
    # missing attribute stays duck-compatible empty.
    try:
        raw_failed_scopes = getattr(context, "failed_scopes", [])
    except BaseException:  # noqa: BLE001 - sync surface, no await point
        raw_failed_scopes = ["unknown"]
    failed_scopes = _clean_failed_scopes(raw_failed_scopes)
    if failed_scopes:
        # A failed scope is always named in the reason, whatever status the
        # caller claimed; a healthy-looking status (incl. Cyrillic
        # look-alike spelling of OK) is downgraded, never attested clean.
        # Invisible glyphs are removed before the healthy comparison:
        # "OK\u2800" reads as healthy, so it must downgrade like "OK",
        # not slip past as merely UNKNOWN beside a real failure.
        raw_folded = _fold_healthy(plain_status) if plain_status else ""
        if (receipt_status.translate(_STATUS_FOLD) in _HEALTHY_STATUSES
                or raw_folded in _HEALTHY_STATUSES):
            receipt_status = "DEGRADED_PARTIAL"

    # Unreadable counts attest nothing: they enter the receipt as 0,
    # never as a crash and never as invented evidence. Keys are exact
    # bounded inert labels: a padded/fullwidth/variation-selector key
    # is a twin partition and is dropped, not attested and not a crash
    # at the types boundary. Stored pairs are read via unbound
    # dict.items: a key subclass with forged __hash__/__eq__ must not
    # fetch another entry's value through a lookup, and dirty padding
    # must not hide the real counts behind the scan cap.
    raw_sources = _safe_attr(context, "sources", None)
    source_counts = {}
    counts_truncated = False
    counts_scan_truncated = False
    if _real_isinstance(raw_sources, dict):
        # Dirty padding past the scan cap must not hide real counts
        # silently: an unscanned tail is named in the reason
        # (2026-12-17 probe: 8192 dirty keys hid episodes=7).
        counts_scan_truncated = dict.__len__(raw_sources) > _MAX_FAILED_SCOPE_SCAN
        for raw_key, value in itertools.islice(
                dict.items(raw_sources), _MAX_FAILED_SCOPE_SCAN):
            key = _plain(raw_key, 4096)
            if (key is None or not key or len(key) > 64
                    or key != key.strip()
                    or any(ch.isspace() or unicodedata.category(ch)
                           in ("Cc", "Cf", "Cs", "Zl", "Zp") for ch in key)
                    or _is_twin_spelling(key)):
                continue
            if key not in source_counts \
                    and len(source_counts) >= _MAX_SOURCE_COUNT_KEYS:
                # Over the key cap: flag it in the reason, never drop
                # attested counts silently (2026-12-16 probe).
                counts_truncated = True
                continue
            source_counts[key] = (
                value if type(value) is int
                and 0 < value <= _MAX_SOURCE_COUNT else 0)
    # Assemble last, provenance first: appending suffixes to a long
    # caller reason let the 2000-char cap tail-cut them silently.
    receipt_reason = _assemble_reason(
        receipt_reason, reason_truncated, failed_scopes, counts_truncated,
        counts_scan_truncated)
    try:
        query_sha256 = query_fingerprint(query)
    except BaseException:  # noqa: BLE001 - sync surface, no await point
        # Empty/dirty query attests no query identity; the fail-soft
        # degraded path must not crash on it and block the reply.
        query_sha256 = ""
    return ContextReceipt(
        status=receipt_status,
        requested_mode=_inert_token(requested_mode, "auto"),
        effective_mode=_inert_token(effective_mode, "unknown"),
        reason=receipt_reason,
        source_ids=normalized_ids,
        source_counts=source_counts,
        query_sha256=query_sha256,
        context_sha256=_context_digest(text),
        max_tokens=_safe_token_bound(max_tokens),
        token_estimate=_safe_token_bound(_safe_attr(context, "token_estimate", 0)),
        # The producer appends the marker at the very end; a marker
        # quoted inside remembered text is content, not truncation.
        truncated=_is_truncated(text),
        authoritative=False,
        writes_performed=False,
    )


def degraded_context(*, query: str, status: str, reason: str, max_tokens: int) -> ContextResult:
    """Return an empty fail-soft context with an auditable non-authoritative receipt.

    An empty degraded context never attests a healthy status: a caller
    passing OK/SUCCESS here would publish a failed recall as clean."""
    plain_status = _plain(status, 4096)
    token = _inert_token(status, "", upper=True)
    # Empty/falsy/non-ASCII/dirty status is no status at all: it must
    # not slip past the healthy check and attest OK on empty context.
    if not token or token.translate(_STATUS_FOLD) in _HEALTHY_STATUSES \
            or (plain_status is not None
                and _fold_healthy(plain_status) in _HEALTHY_STATUSES):
        status = "DEGRADED_ERROR"
    empty = ContextResult(
        text="",
        token_estimate=0,
        sources={"episodes": 0, "entities": 0, "edges": 0, "communities": 0},
    )
    empty.receipt = build_context_receipt(
        query=query,
        context=empty,
        requested_mode="auto",
        effective_mode="none",
        reason=reason,
        status=status,
        max_tokens=max_tokens,
    )
    return empty


def recall_guard_fields(context_receipt: ContextReceipt | None) -> dict:
    """Shared pure metadata contract for legacy and atomic chat finalization."""
    def _positive(value: object) -> bool:
        # Счётчик не-int ("many"/None) раньше ронял guard ValueError;
        # нечитаемый счётчик — не доказательство recall, просто не > 0.
        # True — не счётчик (int(True)==1 врал бы), inf — OverflowError в int().
        # Exact types only: an int subclass __int__ can forge positivity.
        if type(value) is int:
            return value > 0
        if type(value) is float:
            return math.isfinite(value) and value > 0
        return False

    # A receipt mutated after construction must not crash the guard or
    # attest garbage: unreadable token/counts are "not derived", a bare
    # string source_ids is never its characters, and only a real sha256
    # hex digest is passed on to the graph. Plain copies and unbound
    # container access throughout: subclass hooks forge none of it.
    present = context_receipt is not None
    # A receipt tampered after construction (object.__setattr__,
    # dict.__setitem__ on the frozen counts, object.__new__ forgery)
    # must not attest recall: seal/shape revalidation gates derived.
    receipt_valid = False
    if present and type(context_receipt) is ContextReceipt:
        try:
            context_receipt._validate()
            receipt_valid = True
        except BaseException:  # noqa: BLE001 - sync surface, no await
            # point: a forged receipt raising BaseException from a
            # field hook attests no recall, never crashes the guard.
            receipt_valid = False
    counts = _safe_attr(context_receipt, "source_counts", None) if present else None
    plain_status = _plain(_safe_attr(context_receipt, "status", ""), 4096)

    def _digest(value) -> str | None:
        plain = _plain(value, 4096)
        return plain if plain is not None and _SHA256_RE.match(plain) else None

    # Recall-derived means memory text was actually exposed: the
    # empty-context digest and invented count keys ("banana": 5 over
    # text="") attested recall that never happened (2026-12-16).
    context_digest = _digest(
        _safe_attr(context_receipt, "context_sha256", None)) if present else None
    known_counts_positive = _real_isinstance(counts, dict) and any(
        _plain(raw_key, 64) in ("episodes", "entities", "edges",
                                "communities")
        and _positive(value)
        # Stored pairs via unbound dict.items: a forged key hash/eq
        # must not fetch another entry, dirty padding must not hide
        # the real positive count behind a small scan cap.
        for raw_key, value in itertools.islice(
            dict.items(counts), _MAX_FAILED_SCOPE_SCAN))
    derived = bool(
        present
        and receipt_valid
        and plain_status is not None
        and plain_status.strip().upper() in {"OK", "DEGRADED_PARTIAL"}
        and _safe_token_bound(
            _safe_attr(context_receipt, "token_estimate", 0)) > 0
        and context_digest is not None
        and context_digest != _EMPTY_CONTEXT_SHA256
        and known_counts_positive
    )

    raw_ids = _safe_attr(context_receipt, "source_ids", None) if derived else None
    raw_id_list = list(itertools.islice(
        _plain_iter(raw_ids), MAX_RECEIPT_SOURCE_IDS + 1)) \
        if _real_isinstance(raw_ids, (list, tuple)) else []
    source_ids = sorted(
        {item for item in (_inert_id(v) for v in raw_id_list) if item}
    )[:MAX_RECEIPT_SOURCE_IDS]
    return {
        "recall_derived": derived,
        "recall_context_sha256": context_digest if derived else None,
        "recall_query_sha256": _digest(
            _safe_attr(context_receipt, "query_sha256", None)) if present else None,
        "recall_source_ids": source_ids,
        # Over-cap ids are dropped with a flag, never silently.
        "recall_source_ids_truncated":
            len(raw_id_list) > MAX_RECEIPT_SOURCE_IDS,
        "recall_guard_authoritative": False,
    }


async def persist_recall_guard_metadata(
    graphiti,
    *,
    episode_uuid: str,
    context_receipt: ContextReceipt | None,
) -> dict:
    """Legacy exact-UUID recall metadata update; does not grant authority."""
    # Exact id only: a padded/look-alike uuid is a different identity and
    # is refused, never cleaned into the real episode. The episode must
    # exist exactly once and be visible — recall metadata must not write
    # onto a deleted/erasure-quarantined episode (resurrection) or onto
    # every duplicate copy of a uuid.
    plain_uuid = _plain(episode_uuid, 4096)
    if plain_uuid is None or _inert_id(plain_uuid) != plain_uuid:
        raise ValueError("episode_uuid must be one exact inert id")
    episode_uuid = plain_uuid
    fields = recall_guard_fields(context_receipt)
    # A hung driver must not hang the turn forever. bounded_await,
    # not wait_for(shield(...)) (2026-12-16 probe): the shield
    # already discarded a cancel-swallowing driver's late result,
    # but a self-cancelling driver escaped as outer cancellation, a
    # driver TimeoutError propagated raw (message included) as if
    # the budget had expired, and a Future subclass with a forged
    # records payload attested a persist that never happened.
    # bounded_await refuses the subclass and converts self-cancel /
    # driver TimeoutError to RuntimeError; only a real budget expiry
    # is TimeoutError (write outcome unknown, reconcile), and outer
    # cancellation still propagates.
    result = await bounded_await(graphiti.driver.execute_query(
        """
        MATCH (e:Episodic {uuid:$uuid})
        WITH collect(e) AS episodes
        WHERE size(episodes) = 1
        WITH episodes[0] AS e
        WHERE coalesce(e.deleted, false) = false
          AND coalesce(e.erasure_quarantined, false) = false
        SET e.recall_derived=$recall_derived,
            e.recall_context_sha256=$context_sha256,
            e.recall_query_sha256=$query_sha256,
            e.recall_source_ids=$source_ids,
            e.recall_guard_authoritative=false
        RETURN e.uuid AS uuid
        """,
        uuid=episode_uuid,
        recall_derived=fields["recall_derived"],
        context_sha256=fields["recall_context_sha256"],
        query_sha256=fields["recall_query_sha256"],
        source_ids=fields["recall_source_ids"],
    ), _PERSIST_TIMEOUT_SECONDS)
    records = _safe_attr(result, "records", None)
    # Exactly one record, and it must name the exact episode written:
    # an empty list subclass with lying __bool__, a duplicate row, or
    # a row for another uuid must not attest this persist.
    record_count = (
        list.__len__(records) if _real_isinstance(records, list)
        else tuple.__len__(records) if _real_isinstance(records, tuple) else 0)
    returned_uuid = None
    if record_count == 1:
        record = (list.__getitem__(records, 0) if _real_isinstance(records, list)
                  else tuple.__getitem__(records, 0))
        if _real_isinstance(record, dict):
            # Stored pairs only: forged key hash/eq fetches nothing.
            for raw_key, raw_value in dict.items(record):
                if _plain(raw_key, 64) == "uuid":
                    returned_uuid = _plain(raw_value, 4096)
                    break
        else:
            getter = _safe_attr(record, "get", None)
            if callable(getter):
                try:
                    returned_uuid = _plain(getter("uuid"), 4096)
                except BaseException:  # noqa: BLE001 - sync getter call;
                    # a forged record attests no persist.
                    returned_uuid = None
    if record_count != 1 or returned_uuid != episode_uuid:
        raise LookupError(
            "episode missing or ambiguous, erased or quarantined for "
            f"recall guard metadata: {episode_uuid}")
    return {
        "episode_uuid": episode_uuid,
        "recall_derived": fields["recall_derived"],
        "authoritative": False,
    }
