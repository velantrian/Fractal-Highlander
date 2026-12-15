"""Bounded context receipts and recall-derived turn metadata.

These helpers make memory use observable without creating a second memory,
retrieval, evidence, or truth authority. A receipt describes context exposure;
it is not evidence. Recall-derived metadata prevents model repetition from being
mistaken for an independent confirmation signal.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
import unicodedata

from core.recall_telemetry import query_fingerprint
from core.types import ContextReceipt, ContextResult

MAX_RECEIPT_SOURCE_IDS = 10_000
_MAX_TOKEN_BOUND = 10**9
_MAX_SOURCE_COUNT = 10**12
_MAX_SOURCE_ID_CHARS = 512
_MAX_SOURCE_COUNT_KEYS = 256
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# Cyrillic look-alikes of the Latin letters in OK/SUCCESS: a status spelled
# with them reads as healthy but is a different token, so the failed-scope
# downgrade must compare the folded spelling, not the raw one.
_STATUS_FOLD = str.maketrans({
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K",
    "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
    "\u0421": "C", "\u0422": "T", "\u0425": "X",
})
_HEALTHY_STATUSES = {"OK", "SUCCESS", "SUCCEEDED", "HEALTHY"}


def _plain(value, max_chars: int) -> str | None:
    """Exact str rebuilt without subclass hooks, or None. A str subclass
    with lying strip/upper/translate/__str__ must not attest a status,
    id or scope it does not actually hold (2026-12-15)."""
    if not isinstance(value, str) or str.__len__(value) > max_chars:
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
    except Exception:
        return default


def _plain_iter(values):
    """Unbound iterators: a list/tuple/dict subclass cannot inject hooks
    that forge or hide the attested entries."""
    if isinstance(values, list):
        return list.__iter__(values)
    if isinstance(values, tuple):
        return tuple.__iter__(values)
    if isinstance(values, dict):
        return dict.__iter__(values)
    return iter(values)


def _inert_id(value) -> str | None:
    """One exact source/episode id, or None: bounded, no whitespace or
    invisible characters, never cleaned into a different identity."""
    plain = _plain(value, 4096)
    if plain is None:
        return None
    item = plain.strip()
    if not item or len(item) > _MAX_SOURCE_ID_CHARS:
        return None
    if any(ch.isspace() or unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp")
           for ch in item):
        return None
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


def _clean_failed_scopes(value) -> list[str]:
    """Mutated failed_scopes: a bare string is one scope, never its
    characters; dirty items are dropped, count/length bounded."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    cleaned = []
    for raw in itertools.islice(_plain_iter(value), 32):
        plain = _plain(raw, 4096)
        if plain is None:
            continue
        item = plain.strip()
        if item and len(item) <= 64 and not any(
            unicodedata.category(ch) in ("Cc", "Cf", "Cs") for ch in item
        ):
            cleaned.append(item)
    return cleaned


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
    elif isinstance(raw_text, str):
        # Subclass hooks (__len__/slice/__contains__) must not change
        # what the digest and truncated flag attest.
        text = str.encode(raw_text, "utf-8", "surrogatepass").decode(
            "utf-8", "surrogatepass")
    else:
        text = ""
    raw_ids = _safe_attr(context, "source_ids", []) if source_ids is None else source_ids
    if isinstance(raw_ids, (str, bytes, dict)):
        # "abc" recorded per character / dict by keys would attest
        # source ids that were never exposed (2026-12-15).
        raise TypeError("source_ids must be a list of strings")
    # Bounded consumption: an endless generator must hit the receipt bound,
    # not hang list() forever (2026-12-15). Dirty ids (newline-forging,
    # overlong, whitespace look-alikes) are dropped, never attested and
    # never crash the receipt via the strict types boundary.
    raw_list = list(itertools.islice(
        _plain_iter(raw_ids if raw_ids is not None else []),
        MAX_RECEIPT_SOURCE_IDS + 1))
    if len(raw_list) > MAX_RECEIPT_SOURCE_IDS:
        raise ValueError("source_ids exceeds receipt bound")
    normalized_ids = sorted(
        {item for item in (_inert_id(value) for value in raw_list) if item}
    )

    # Статус нормализуем: "ok" раньше обходил DEGRADED_PARTIAL при failed_scopes.
    # Plain copy first: a subclass __str__/upper/translate could attest
    # "OK" while hiding from the healthy-status downgrade below.
    plain_status = _plain(status, 4096)
    if plain_status is None:
        receipt_status = (
            "OK" if type(status) in (type(None), bool, int, float)
            and not status else "UNKNOWN")
    else:
        receipt_status = plain_status.strip().upper() or "OK"
    receipt_reason = _plain(reason, 1_000_000) or ""
    failed_scopes = _clean_failed_scopes(_safe_attr(context, "failed_scopes", []))
    if failed_scopes:
        # A failed scope is always named in the reason, whatever status the
        # caller claimed; a healthy-looking status (incl. Cyrillic
        # look-alike spelling of OK) is downgraded, never attested clean.
        if receipt_status.translate(_STATUS_FOLD) in _HEALTHY_STATUSES:
            receipt_status = "DEGRADED_PARTIAL"
        failed = ", ".join(failed_scopes)
        receipt_reason = (
            f"{receipt_reason}; failed scopes: {failed}"
            if receipt_reason else f"failed scopes: {failed}"
        )

    plain_requested = _plain(requested_mode, 4096)
    plain_effective = _plain(effective_mode, 4096)
    # Unreadable counts attest nothing: they enter the receipt as 0,
    # never as a crash and never as invented evidence. Keys are
    # bounded inert labels; a 100k/bidi key is dropped, not attested.
    # Unbound dict access: a dict subclass items() must not forge counts.
    raw_sources = _safe_attr(context, "sources", None)
    source_counts = {}
    if isinstance(raw_sources, dict):
        for raw_key in itertools.islice(_plain_iter(raw_sources),
                                        _MAX_SOURCE_COUNT_KEYS):
            key = _plain(raw_key, 4096)
            if (key is None or not key.strip() or len(key) > 64 or any(
                    unicodedata.category(ch) in ("Cc", "Cf", "Cs")
                    for ch in key)):
                continue
            value = dict.__getitem__(raw_sources, raw_key)
            source_counts[key] = (
                value if type(value) is int
                and 0 < value <= _MAX_SOURCE_COUNT else 0)
    try:
        query_sha256 = query_fingerprint(query)
    except Exception:
        # Empty/dirty query attests no query identity; the fail-soft
        # degraded path must not crash on it and block the reply.
        query_sha256 = ""
    return ContextReceipt(
        status=receipt_status,
        requested_mode=plain_requested if plain_requested and plain_requested.strip() else "auto",
        effective_mode=plain_effective if plain_effective and plain_effective.strip() else "unknown",
        reason=receipt_reason,
        source_ids=normalized_ids,
        source_counts=source_counts,
        query_sha256=query_sha256,
        context_sha256=_context_digest(text),
        max_tokens=_safe_token_bound(max_tokens),
        token_estimate=_safe_token_bound(_safe_attr(context, "token_estimate", 0)),
        truncated="[Контекст обрезан по лимиту]" in text,
        authoritative=False,
        writes_performed=False,
    )


def degraded_context(*, query: str, status: str, reason: str, max_tokens: int) -> ContextResult:
    """Return an empty fail-soft context with an auditable non-authoritative receipt."""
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
    counts = _safe_attr(context_receipt, "source_counts", None) if present else None
    plain_status = _plain(_safe_attr(context_receipt, "status", ""), 4096)
    derived = bool(
        present
        and plain_status is not None
        and plain_status.strip().upper() in {"OK", "DEGRADED_PARTIAL"}
        and _safe_token_bound(
            _safe_attr(context_receipt, "token_estimate", 0)) > 0
        and isinstance(counts, dict)
        and any(_positive(dict.__getitem__(counts, key))
                for key in itertools.islice(_plain_iter(counts),
                                            _MAX_SOURCE_COUNT_KEYS))
    )

    def _digest(value) -> str | None:
        plain = _plain(value, 4096)
        return plain if plain is not None and _SHA256_RE.match(plain) else None

    raw_ids = _safe_attr(context_receipt, "source_ids", None) if derived else None
    source_ids = sorted(
        {item for item in (_inert_id(v) for v in itertools.islice(
            _plain_iter(raw_ids), MAX_RECEIPT_SOURCE_IDS)) if item}
    ) if isinstance(raw_ids, (list, tuple)) else []
    return {
        "recall_derived": derived,
        "recall_context_sha256": _digest(
            _safe_attr(context_receipt, "context_sha256", None)) if derived else None,
        "recall_query_sha256": _digest(
            _safe_attr(context_receipt, "query_sha256", None)) if present else None,
        "recall_source_ids": source_ids,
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
    result = await graphiti.driver.execute_query(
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
    )
    records = _safe_attr(result, "records", None)
    # An empty list subclass with lying __bool__ must not attest a
    # persist that matched no episode.
    if not (isinstance(records, (list, tuple))
            and (list.__len__(records) if isinstance(records, list)
                 else tuple.__len__(records)) > 0):
        raise LookupError(
            "episode missing or ambiguous, erased or quarantined for "
            f"recall guard metadata: {episode_uuid}")
    return {
        "episode_uuid": episode_uuid,
        "recall_derived": fields["recall_derived"],
        "authoritative": False,
    }
