"""Bounded, process-local registry of background write outcomes.

Chat turns and long documents are persisted in background tasks (``spawn``), so the
HTTP response cannot carry the final result. Each write gets a unique ``persist_id``;
its status starts as ``pending`` and is replaced by the final outcome
(persisted / partial / unconfirmed / failed / unknown). Callers poll ``GET /persist/{persist_id}``.

Bounded by last record/update order: entries are evicted beyond ``MAX_ENTRIES`` so the map cannot grow
without limit. Eviction is owner-fair: a flood evicts the flooding
owner's own oldest entries first (then the largest owner's), so
foreign volume cannot push out another user's terminal/pending
entry and re-record its id under a new owner/verdict. An honestly
evicted id leaves a bounded tombstone: it reads back as ``None``
(endpoint returns 404) — never as success — and cannot be reborn
under a different owner or a different terminal verdict while the
tombstone lives; the same owner may still complete a pending entry
or repeat the identical terminal verdict.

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
error (that would let a later writer forge which episode landed). A verdict
its own chunk counters refute (``persisted`` beside failed chunks,
``failed`` with every chunk added, ``partial`` over a complete partition)
is refused, never attested.
"""
from __future__ import annotations

import re
import threading
import time
import unicodedata
import uuid
from collections import OrderedDict
from typing import Any

from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    is_mixed_script_identifier,
)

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
# Evicted id -> (owner, outcome fields): bounded like the registry.
_tombstones: "OrderedDict[str, tuple[Any, dict[str, Any]]]" = OrderedDict()

# Visual-twin identity for registry keys / owner fairness only (same
# registries as Observer/access_gate/config/gateway/memory_ops,
# probed 2026-12-16): "chat:l1" beside "chat:I1", "chat:O0" beside
# "chat:00", "Chat:abc" beside "chat:abc" minted parallel entries
# rendering as one id, and twin-spelled owners split eviction counts
# so a flood could evict an honest owner's entry.  Mixed-script
# twins were already refused by _clean_id; same-script l/I/1, O/0
# and case twins were not.  S/5, Z/2, B/8, rn/m, cl/d stay distinct;
# stored ids/owners keep their verbatim spelling, only keys fold,
# and a twin spelling never reads or completes the stored entry.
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


def _owner_key(user_id: Any) -> Any:
    return None if user_id is None else _identity_key(user_id)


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
    # Classify by the real type, never isinstance: isinstance consults
    # __class__, so a hostile property raising KeyboardInterrupt /
    # SystemExit / custom BaseException escaped verbatim with its
    # secret through every entry point (persist_id, user_id, status,
    # error, episode, kind), and a __class__=str spoof crashed
    # str.__len__ with a raw TypeError (probe 2026-12-17: 38/38).
    # A real str subclass still passes and is read via the base class.
    if not issubclass(type(value), str) or str.__len__(value) > limit:
        return None
    return str.__getitem__(value, slice(None))


# Blank glyphs render as nothing while passing category checks: braille
# blank, object replacement, Hangul/Khmer fillers, combining grapheme
# joiner. "chat:abc\u2800" / "owner\ue000" minted parallel registry
# entries rendering as the real id/owner; private-use (Co) and
# noncharacters (Cn) did the same and passed the old category list.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    # Egyptian full/half blank (Lo) and musical null notehead (So)
    # render as nothing yet pass letter/symbol category checks:
    # "chat:abc<U+13441>" minted a parallel registry entry and a
    # blank-only suffix/owner attested. Lost sign U+13443 / real
    # notehead U+1D158 are visible and stay legal.
    "\U00013441\U00013442\U0001d159")
# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) render as nothing inside echoed error text, so the
# Mn category alone cannot separate them from visible combining
# accents (cafe + U+0301 stays legal): "disk full"+U+180B was a twin.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
# The nine Mc viramas / musical stems every other guard refuses: after
# a foreign base they render as nothing, so "disk full"+U+A9C0 echoed
# as a twin of the honest error and a virama-only error attested a
# phantom reason. _clean_id already refused them via
# is_mixed_script_identifier; _clean_error did not.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _has_visible_base(text: str) -> bool:
    # L/N/So only: every S let a bare "$"/"€" (Sc) attest a persist
    # suffix, owner and episode; "$100" (digit) and "☀" (So) stay legal.
    return any(
        ch not in _BLANK_GLYPHS
        and ch not in _MC_VIRAMAS
        and ch not in _FORMAT_MN
        and (unicodedata.category(ch)[0] in "LN"
             or unicodedata.category(ch) == "So")
        for ch in text
    )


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
        or any(ch in _BLANK_GLYPHS or ch in _FORMAT_MN for ch in cleaned)
        or any(unicodedata.category(ch) in
               {"Cc", "Cf", "Cs", "Zl", "Zp", "Co", "Cn"}
               for ch in cleaned)
        or not _has_visible_base(cleaned)
        # Fullwidth/ligature forms render as the plain id but key a
        # second entry; refuse the unstable form, never canonicalise.
        or unicodedata.normalize("NFKC", cleaned) != cleaned
        or is_mixed_script_identifier(cleaned)
        # Path/bracket look-alikes (fraction slash, lenticular
        # brackets) and ASCII / \ [] mint a path-like parallel
        # user/episode identity; same central registry as
        # identity/config/authorship.
        or any(c in IDENTIFIER_PATH_BRACKET_LOOKALIKES or c in "/\\[]"
            # Box/colon separator twins (central registries): render as
            # "velan|x"/"velan:x" yet keyed a parallel id beside it.
            or c in MODEL_SEPARATOR_BOX_LOOKALIKES
            or c in IDENTIFIER_COLON_LOOKALIKES
               for c in cleaned)
    ):
        return None
    return cleaned


def _clean_persist_id(value: Any) -> str | None:
    """A ``kind:suffix`` persist id, or None.

    Ids are minted by ``new_persist_id`` as ``kind:hex``; an arbitrary
    string ("../../etc", "a/b", no colon at all) is not a persist id
    and must not become a registry key echoed by the endpoint.
    """
    cleaned = _clean_id(value)
    if cleaned is None or "/" in cleaned or "\\" in cleaned:
        return None
    kind, sep, suffix = cleaned.partition(":")
    # Kind must start with a letter/digit and stay identifier-shaped
    # (".:.", "-:x", an emoji or invisible kind is not a persist id;
    # a composed "café:1" stays legal), and the suffix itself needs
    # a visible base ("chat:..." attests nothing).
    if (not sep or ":" in suffix
            or not re.match(r"[^\W_][\w.-]{0,63}\Z", kind)
            or not _has_visible_base(suffix)):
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
        elif ch in _BLANK_GLYPHS or unicodedata.category(ch) in {"Co", "Cn"}:
            # Private-use/noncharacter/blank glyphs render as nothing
            # (or a missing-glyph box) in the echoed error and logs.
            continue
        elif ch in _MC_VIRAMAS or ch in _FORMAT_MN \
                or unicodedata.category(ch) == "Me":
            # Mc viramas / enclosing marks after a foreign base render
            # as nothing: "disk full"+U+A9C0 is a twin, not evidence.
            continue
        elif ("\ufe00" <= ch <= "\ufe0f"
                or "\U000e0100" <= ch <= "\U000e01ef") and not (
                ch in ("\ufe0e", "\ufe0f")
                and out and unicodedata.category(out[-1]) == "So"):
            # Stray variation selector twins the error (probed
            # 2026-12-17: VS1-VS14 and VS17-VS256 survived, 254/256,
            # while _clean_id already refused them; the echoed error
            # rendered identically to the honest one). Only the
            # text/emoji presentation selectors after a symbol base
            # stay: "❤️" keeps its selector.
            continue
        else:
            out.append(ch)
    cleaned = unicodedata.normalize("NFC", "".join(out))
    if plain and not _has_visible_base(cleaned):
        # An error made only of invisible marks, punctuation or a bare
        # currency sign attests a failure reason with no visible base;
        # refuse, don't echo phantom.
        return None
    return cleaned


def _plain_dict(value: Any, max_items: int) -> dict[str, Any] | None:
    """Rebuild a mapping from its real items with plain-str keys.

    A dict subclass can forge get()/__iter__/values() so validation
    sees a persisted verdict the stored mapping does not hold, and a
    str-subclass key can claim a whitelisted name. dict.items/len
    unbound read the real mapping; keys are rebuilt plain.
    """
    # Real-type classification as in _plain_bounded: a hostile
    # __class__ leaked BaseException+secret through outcome/chunks,
    # a __class__=dict spoof crashed dict.__len__ (probe 2026-12-17).
    if not issubclass(type(value), dict) or dict.__len__(value) > max_items:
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
    # A pending entry attests nothing yet: carrying an episode, an
    # error or counters would let a pre-verdict record forge which
    # episode landed. "persisted" with an error is a contradiction
    # the pipeline never produces (warnings attach only to
    # non-persisted document outcomes).
    if status == PERSIST_PENDING and (
        episode_uuid is not None or error is not None or "chunks" in fields
    ):
        return None
    if status == "persisted" and error is not None:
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
        # Counters without their total describe nothing bounded:
        # added=10**12 beside failed_chunks=10**12 attested a
        # partition of a document that was never counted.
        if total is None and len(chunks) > 0:
            return None
        if total is not None and (
            any(v > total for k, v in chunks.items() if k != "chunks")
            or sum(chunks.get(k, 0) for k in _PARTITION_COUNTERS) > total
        ):
            return None
        # Status/counter contradictions are not outcomes: the counters
        # are the evidence for the verdict word, so a verdict its own
        # counters refute ("persisted" beside failed chunks, "failed"
        # with every chunk added, "partial" over a complete partition)
        # must not attest. Same completeness rule the producer applies
        # (knowledge.ingest._completeness): complete = every chunk
        # confirmed, none bad/uncertain; unconfirmed = uncertain with
        # nothing confirmed or nothing bad; failed = nothing confirmed
        # and nothing uncertain; partial = some confirmed, some bad.
        # A full counter set must recompute to exactly this status;
        # a subset must not already refute it on the counters present
        # (missing counters are unknown, never read as zero evidence
        # for a stronger verdict — "persisted" therefore needs the
        # full set, as the producer downgrades it otherwise).
        confirmed = chunks.get("added", 0) + chunks.get("skipped_existing", 0)
        uncertain = (chunks.get("skipped_claim_held", 0)
                     + chunks.get("unconfirmed_existing", 0)
                     + chunks.get("unconfirmed_writes", 0))
        bad = chunks.get("failed_chunks", 0) + chunks.get("degraded_chunks", 0)
        if len(chunks) == len(_CHUNK_COUNTERS):
            if total == 0:
                expected = "failed"
            elif confirmed == total and not bad and not uncertain:
                expected = "persisted"
            elif uncertain and (confirmed == 0 or not bad):
                expected = "unconfirmed"
            elif confirmed == 0:
                expected = "failed"
            else:
                expected = "partial"
            if status != expected and status != "unknown":
                return None
        elif status == "persisted":
            return None  # incomplete counters cannot attest complete
        elif status == "partial" and (
            total == 0
            or (confirmed == total and not bad and not uncertain)
            or (confirmed == 0 and ("added" in chunks
                                    or "skipped_existing" in chunks))
        ):
            return None
        elif status == "failed" and (confirmed > 0 or uncertain > 0):
            return None
        elif status == "unconfirmed" and (
            total == 0 or (bad > 0 and confirmed > 0)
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
    clean_id = _clean_persist_id(persist_id)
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
    key = _identity_key(persist_id)
    with _lock:
        prev = _outcomes.get(key)
        if prev is not None and prev.get("persist_id") != persist_id:
            return False  # visual twin of a live id: not a second entry
        if prev is None and key in _tombstones:
            if _tombstones[key][1].get("persist_id") != persist_id:
                return False  # twin of an evicted id stays evicted
            # Evicted is not forgotten: the tombstone carries the same
            # owner/verdict rules as a live entry, so flood-then-replay
            # cannot rebirth the id under another owner or verdict.
            tomb_owner, tomb_fields = _tombstones[key]
            prev = {**tomb_fields, "user_id": tomb_owner}
            if prev.get("status") != PERSIST_PENDING:
                same = all(prev.get(k) == entry.get(k) for k in _OUTCOME_FIELDS)
                if not same:
                    return False
                if user_id is not None and user_id != tomb_owner:
                    return False
                # Identical repeat by the owner re-stores below.
                if user_id is None:
                    user_id = tomb_owner
                del _tombstones[key]
                prev = None
            else:
                if user_id is not None and user_id != tomb_owner:
                    return False
                if user_id is None:
                    user_id = tomb_owner
                del _tombstones[key]
                prev = None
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
                if user_id is not None and user_id != prev_owner:
                    return False
                return True
            prev_owner = prev.get("user_id")
            if user_id is not None and user_id != prev_owner:
                # Ownership is not transferable by recording, and an
                # ownerless (internal) entry cannot be adopted by the
                # first named user who records over it.
                return False
            if user_id is None:
                user_id = prev_owner
            del _outcomes[key]
        entry["user_id"] = user_id
        _outcomes[key] = entry
        while len(_outcomes) > MAX_ENTRIES:
            _evict_one(incoming_owner=user_id, keep_id=key)
    return True


def _evict_one(*, incoming_owner: str | None, keep_id: str) -> None:
    """Evict one entry, owner-fair, leaving a tombstone.

    A flood must spend its own budget: the incoming owner's oldest
    entry goes first; failing that, the oldest entry of the owner
    holding the most entries. Only a registry of singletons evicts
    the globally oldest. The just-recorded entry is newest, so it
    is never its own victim while any older entry exists.
    """
    incoming_key = _owner_key(incoming_owner)
    victim_id = None
    for cand_id, cand in _outcomes.items():
        if cand_id != keep_id and _owner_key(cand.get("user_id")) == incoming_key:
            victim_id = cand_id
            break
    if victim_id is None:
        counts: dict[Any, int] = {}
        for cand in _outcomes.values():
            k = _owner_key(cand.get("user_id"))
            counts[k] = counts.get(k, 0) + 1
        biggest = max(counts.values())
        for cand_id, cand in _outcomes.items():
            if cand_id != keep_id and counts[_owner_key(cand.get("user_id"))] == biggest:
                victim_id = cand_id
                break
    victim = _outcomes.pop(victim_id)
    _tombstones[victim_id] = (
        victim.get("user_id"),
        {**{k: (dict(victim[k]) if k == "chunks" and k in victim
                else victim.get(k)) for k in _OUTCOME_FIELDS},
         "persist_id": victim.get("persist_id")},
    )
    _tombstones.move_to_end(victim_id)
    while len(_tombstones) > MAX_ENTRIES:
        _tombstones.popitem(last=False)


def mark_pending(persist_id: str, *, user_id: str | None) -> None:
    record(persist_id, {"status": PERSIST_PENDING, "episode_uuid": None, "error": None}, user_id=user_id)


def get(persist_id: str, *, user_id: str | None = None) -> dict[str, Any] | None:
    clean_id = _clean_persist_id(persist_id)
    if clean_id is None:
        return None
    persist_id = clean_id
    if user_id is not None:
        user_id = _clean_id(user_id)
        if user_id is None:
            return None
    with _lock:
        entry = _outcomes.get(_identity_key(persist_id))
        if entry is None or entry.get("persist_id") != persist_id:
            return None
        # An ownerless entry is internal-only: naming a user must match exactly.
        if user_id is not None and entry.get("user_id") != user_id:
            return None
        return {**entry, **({'chunks': dict(entry['chunks'])} if 'chunks' in entry else {})}


def clear() -> None:
    with _lock:
        _outcomes.clear()
        _tombstones.clear()
