"""Bounded, process-local registry of background write outcomes.

Chat turns and long documents are persisted in background tasks (``spawn``), so the
HTTP response cannot carry the final result. Each write gets a unique ``persist_id``;
its status starts as ``pending`` and is replaced by the final outcome
(persisted / partial / unconfirmed / failed / unknown). Callers poll ``GET /persist/{persist_id}``.

Bounded by last record/update order: oldest entries are evicted beyond ``MAX_ENTRIES`` so the map cannot grow
without limit. Evicted/unknown ids read back as ``None`` (endpoint returns 404) —
never as success.

Status honesty: only the known status vocabulary is stored (a numeric or
invented status is not an outcome), a terminal status is never downgraded
back to ``pending`` or overwritten by a different terminal verdict (the
first final word stands; a repeat is not new evidence), and an entry's
owner cannot be reassigned by a later record under another user.

Only the outcome vocabulary the pipeline itself produces is stored
(``status`` / ``episode_uuid`` / ``error`` / document ``chunks`` counters),
each bounded: an arbitrary caller dict must not turn this registry into an
unbounded blob store that ``GET /persist/{id}`` then echoes back verbatim,
and a same-status repeat must not rewrite the first verdict's episode or
error (that would let a later writer forge which episode landed).
"""
from __future__ import annotations

import re
import threading
import time
import unicodedata
import uuid
from collections import OrderedDict
from typing import Any

from core.text_utils import is_mixed_script_identifier

MAX_ENTRIES = 1000
PERSIST_PENDING = "pending"

# Mirrors the PERSIST_* vocabulary declared in simple_chat_agent.py.
_KNOWN_STATUSES = frozenset(
    {PERSIST_PENDING, "persisted", "partial", "failed", "unknown", "unconfirmed"}
)
_KIND = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_MAX_ID_CHARS = 256
_MAX_ERROR_CHARS = 1000
_CHUNK_COUNTERS = frozenset({
    "chunks", "added", "skipped_existing", "skipped_claim_held",
    "unconfirmed_existing", "unconfirmed_writes", "failed_chunks",
    "degraded_chunks",
})
_OUTCOME_FIELDS = frozenset({"status", "episode_uuid", "error", "chunks"})

_lock = threading.Lock()
_outcomes: "OrderedDict[str, dict[str, Any]]" = OrderedDict()


_MAX_COUNTER = 10**12
# Counters that partition the document's chunks (see ingest summary):
# together they can never exceed the chunk total they describe.
_PARTITION_COUNTERS = (
    "added", "skipped_existing", "skipped_claim_held",
    "unconfirmed_existing", "failed_chunks",
)


def _plain_bounded(value: Any, limit: int) -> str | None:
    """Plain-str copy of the real characters, or None when over ``limit``.

    A str subclass can lie through __len__/__eq__/__hash__/strip()/
    __format__: EvilStr("mallory") claiming hash/eq of "owner" read
    another user's verdict, a lying __len__ stored a 5M-char error
    under a 1000 cap, and a lying __format__ forged the persist_id
    prefix. Slicing through str.__getitem__ reads the stored
    characters; str.__len__ is the real length.
    """
    if not isinstance(value, str) or str.__len__(value) > limit:
        return None
    return str.__getitem__(value, slice(None))


def _clean_id(value: Any) -> str | None:
    """An inert identifier, or None. Look-alikes must not mint twins:
    zero-width/bidi/line-separator suffixes, decomposed (NFD) forms and
    mixed-script homoglyphs ("own\\u0435r") are parallel identities."""
    plain = _plain_bounded(value, _MAX_ID_CHARS)
    if not plain:
        return None
    cleaned = unicodedata.normalize("NFC", plain)
    if (
        any(ch.isspace() for ch in cleaned)
        or any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
               for ch in cleaned)
        or is_mixed_script_identifier(cleaned)
    ):
        return None
    return cleaned


def _clean_error(value: Any) -> str | None:
    """Bounded inert error text, or None when not a bounded string.

    The error is echoed by GET /persist/{id} and reaches logs, so
    NUL/ESC/CR (line forging/erasing), bidi/format marks and lone
    surrogates (not UTF-8 encodable) do not survive; Zl/Zp become
    plain newlines. Newline/tab stay: real errors are multiline.
    """
    plain = _plain_bounded(value, _MAX_ERROR_CHARS)
    if plain is None:
        return None
    out = []
    for ch in plain:
        if 0xD800 <= ord(ch) <= 0xDFFF:
            out.append("\ufffd")
        elif unicodedata.category(ch) in {"Zl", "Zp"}:
            out.append("\n")
        elif unicodedata.category(ch) == "Cf" and ch not in ("\u200c", "\u200d"):
            continue
        elif unicodedata.category(ch) == "Cc" and ch not in ("\n", "\t"):
            continue
        else:
            out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def _plain_dict(value: Any, max_items: int) -> dict[str, Any] | None:
    """Rebuild a mapping from its real items with plain-str keys.

    A dict subclass can forge get()/__iter__/values() so validation
    sees a persisted verdict the stored mapping does not hold, and a
    str-subclass key can claim a whitelisted name. dict.items/len
    unbound read the real mapping; keys are rebuilt plain.
    """
    if not isinstance(value, dict) or dict.__len__(value) > max_items:
        return None
    out: dict[str, Any] = {}
    for key, item in dict.items(value):
        plain_key = _plain_bounded(key, 64)
        if plain_key is None or plain_key in out:
            return None
        out[plain_key] = item
    return out


def new_persist_id(kind: str) -> str:
    plain = _plain_bounded(kind, 64)
    if plain is None or not _KIND.match(plain):
        raise ValueError("persist kind must be a short identifier")
    return f"{plain}:{uuid.uuid4().hex}"


def _clean_outcome(outcome: Any) -> dict[str, Any] | None:
    """Whitelist + bound an outcome; None when it is not a real outcome."""
    fields = _plain_dict(outcome, len(_OUTCOME_FIELDS))
    if fields is None or not set(fields) <= _OUTCOME_FIELDS:
        return None
    status = _plain_bounded(fields.get("status"), 32)
    if status not in _KNOWN_STATUSES:
        return None
    episode_uuid = fields.get("episode_uuid")
    if episode_uuid is not None:
        episode_uuid = _clean_id(episode_uuid)
        if episode_uuid is None:
            return None
    error = fields.get("error")
    if error is not None:
        error = _clean_error(error)
        if error is None:
            return None
    entry: dict[str, Any] = {"status": status, "episode_uuid": episode_uuid, "error": error}
    if "chunks" in fields:
        chunks = _plain_dict(fields["chunks"], len(_CHUNK_COUNTERS))
        if chunks is None or not set(chunks) <= _CHUNK_COUNTERS:
            return None
        # Exact ints only: an int subclass with lying __eq__ made a
        # terminal repeat with added=999 read as identical to added=1,
        # and 10**5000 crashed repr/json downstream. Counters are
        # evidence, so they also cannot exceed the total they describe.
        if any(type(v) is not int or not 0 <= v <= _MAX_COUNTER
               for v in chunks.values()):
            return None
        total = chunks.get("chunks")
        if total is not None and (
            any(v > total for k, v in chunks.items() if k != "chunks")
            or sum(chunks.get(k, 0) for k in _PARTITION_COUNTERS) > total
        ):
            return None
        entry["chunks"] = chunks
    return entry


def record(persist_id: str, outcome: dict[str, Any], *, user_id: str | None = None) -> bool:
    """Store an outcome; return False when the record was refused.

    Refused: malformed id/outcome, unknown status or fields, unbounded
    values, downgrading or contradicting a terminal status (including a
    same-status repeat carrying different episode/error/counters),
    reassigning another user's entry.
    """
    clean_id = _clean_id(persist_id)
    if clean_id is None:
        return False
    persist_id = clean_id
    entry = _clean_outcome(outcome)
    if entry is None:
        return False
    if user_id is not None:
        user_id = _clean_id(user_id)
        if user_id is None:
            return False
    entry["persist_id"] = persist_id
    entry["updated_at"] = time.time()
    with _lock:
        prev = _outcomes.get(persist_id)
        if prev is not None:
            prev_status = prev.get("status")
            if prev_status != PERSIST_PENDING:
                # First terminal verdict stands whole, not just its status
                # word: an identical repeat is idempotent, anything else
                # (different status, episode, error or counters) is refused.
                same = all(prev.get(k) == entry.get(k) for k in _OUTCOME_FIELDS)
                if not same:
                    return False
                prev_owner = prev.get("user_id")
                if user_id is not None and prev_owner is not None and user_id != prev_owner:
                    return False
                return True
            prev_owner = prev.get("user_id")
            if user_id is not None and prev_owner is not None and user_id != prev_owner:
                return False  # ownership is not transferable by recording
            if user_id is None:
                user_id = prev_owner
            del _outcomes[persist_id]
        entry["user_id"] = user_id
        _outcomes[persist_id] = entry
        while len(_outcomes) > MAX_ENTRIES:
            _outcomes.popitem(last=False)
    return True


def mark_pending(persist_id: str, *, user_id: str | None) -> None:
    record(persist_id, {"status": PERSIST_PENDING, "episode_uuid": None, "error": None}, user_id=user_id)


def get(persist_id: str, *, user_id: str | None = None) -> dict[str, Any] | None:
    clean_id = _clean_id(persist_id)
    if clean_id is None:
        return None
    persist_id = clean_id
    if user_id is not None:
        user_id = _clean_id(user_id)
        if user_id is None:
            return None
    with _lock:
        entry = _outcomes.get(persist_id)
        if entry is None:
            return None
        # An ownerless entry is internal-only: naming a user must match exactly.
        if user_id is not None and entry.get("user_id") != user_id:
            return None
        return {**entry, **({'chunks': dict(entry['chunks'])} if 'chunks' in entry else {})}


def clear() -> None:
    with _lock:
        _outcomes.clear()
