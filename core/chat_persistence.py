"""Chat persistence primitives.

The database counter is authoritative for turn ordering. Summary source windows
are read back from persisted episodes, never reconstructed from RAM or synthetic
UUIDs.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import unicodedata
from itertools import islice
from time import monotonic
from typing import Any

from core.driver_bounds import bounded_await
from core.erasure_guard import (
    LOCK_ERASURE_CONTROL, ErasureFenceChanged, ensure_erasure_constraints, visible_node,
)
from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES, MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike, has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
)

logger = logging.getLogger(__name__)


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, 5/5 on the deadline
    # path) escaped verbatim with its message instead of the honest
    # incomplete-window return. Same guard as core.llm/core.memory_ops/
    # core.datetime_utils. The logger call itself is sync with no
    # await point, so no genuine cancellation is swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001
        pass


_SHA256 = re.compile(r"[0-9a-f]{64}")
# Digest of no context at all: recall derived from it is recall that
# never happened (same constant as context_guard._EMPTY_CONTEXT_SHA256).
_EMPTY_CONTEXT_SHA256 = hashlib.sha256(b"").hexdigest()
_COVERS = re.compile(r"([1-9][0-9]*)-([1-9][0-9]*)")
# A chat cannot have a trillion turns; an unbounded counter value is
# corruption, not a turn index, and must not certify downstream ranges.
MAX_TURN_INDEX = 10 ** 12
# Summary sources are fed to a model: one unbounded episode body must not
# blow up memory/prompt. Oversized rows are dropped, so the window is
# honestly incomplete and no summary is built from it.
MAX_TURN_CONTENT_CHARS = 1_000_000
# Bound the per-poll row scan: duplicate/corrupt nodes must not make every
# poll walk an endless record stream.
MAX_WINDOW_ROWS_SCANNED = 10_000
# A hung driver must not hang allocation/finalization forever: every
# query here is one small indexed statement, 30s is generous.
QUERY_TIMEOUT_SECONDS = 30.0


def _real_isinstance(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped
    # _require_id/_require_hash/_stored_records/_field verbatim with
    # its secret, and a spoofed __class__=str/list/dict crashed the
    # unbound base reads (str.__len__, list.__iter__, dict.get) with
    # raw TypeError (2026-12-17 probe: 22/28). Real-type
    # classification never consults __class__: honest subclasses
    # still pass and read via the base class, anything else is
    # honestly "not that type" and takes the clean refusal path.
    # Same mirror as core/context_guard.
    return issubclass(type(value), types)


def _plain(value: str) -> str:
    # A str subclass can override strip/__eq__ and forge an identity
    # (Lying("   ").strip() == "owner"); rebuild from stored characters.
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


# Blank-rendering glyphs that are not whitespace/format chars: braille
# blank, Hangul/Khmer fillers, object replacement, combining grapheme
# joiner. "owner\u2800" renders as "owner" but stored raw mints a
# parallel counter/conversation beside it.
# Mc viramas / musical stems render as nothing on a Latin/Cyrillic base
# yet are category Mc, so the category list alone let them twin an id.
# Egyptian full/half blank (U+13441/U+13442, Lo) and musical null
# notehead (U+1D159, So) render as nothing too (probed 2026-12-16:
# "owner"+blank and a blank alone attested as a user/conversation id).
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159") | MC_VIRAMA_GLYPHS
# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) render as nothing: same parallel twin.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Visual-twin identity (same registries as access_gate/memory_ops/
# persist_outcomes, probed 2026-12-16): exact dedupe/self-guards let
# turn uuids "l1"+"I1", "O0"+"00", "ace"+all-Cyrillic "асе",
# "Personal"+"personal" attest as two turns/sources in one call, a
# summary mark its own twin, and twin user/conversation spellings
# mint parallel turn counters rendering as one conversation. Upper
# twins fold before casefold so В/B, Н/H survive; same-script
# l/i->1, o->0 fold too. S/5, Z/2, B/8, rn/m, cl/d stay distinct; a
# single twin-shaped id stays valid and stored ids stay verbatim --
# only in-call twin pairs are refused and the counter skeleton key
# folds (folding stored user/conversation itself would orphan the
# verbatim User/Episodic nodes other modules match exactly).
_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})
# Pipe/backslash twins fold onto the honest "|" (same fold as
# core.identity): _require_id refuses them at the entrance, this is
# legacy defence so a stored "a\u00a6b" collides with honest "a|b"
# in twin pairs and the counter skeleton key instead of attesting
# as a different identity beside it.
_PIPE_SKELETON = str.maketrans(
    {glyph: "|" for glyph in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES})


def _identity_key(value: str) -> str:
    key = unicodedata.normalize("NFKC", value.translate(_SKELETON_UPPER)) \
        .translate(_SKELETON_UPPER).casefold() \
        .translate(_SKELETON).translate(_SAME_SCRIPT) \
        .translate(_PIPE_SKELETON)
    # Non-ASCII Nd digits fold onto their ASCII value ("turn\u0661"
    # is "turn1" to int()/re \d and to every reader): refused at the
    # entrance by _require_id, folded here so a legacy stored twin
    # cannot attest as a different turn/user/conversation. NFKC
    # above already folded fullwidth/math digits; decimal() is
    # defined for every remaining Nd glyph.
    if has_non_ascii_decimal_digit(key):
        key = "".join(
            str(unicodedata.decimal(ch))
            if ord(ch) > 127 and unicodedata.category(ch) == "Nd" else ch
            for ch in key)
    return key


def _require_id(value: Any, name: str) -> str:
    """Exact identity: bounded, no whitespace/format chars, no look-alikes.

    Lists/ints/empty strings used to reach Cypher parameters (or the log
    line) verbatim. So did twins of a real identity: " owner", "own er",
    "owner\\u2028", zero-width/bidi suffixes and mixed-script homoglyphs
    ("own\\u0435r") each minted a parallel counter/conversation that renders
    as the real one. Refuse them; never clean one into the twin it imitates.
    Returns the plain string; callers must use the return value.
    """
    if not _real_isinstance(value, str):
        raise ValueError(f"invalid {name}")
    # Raw length before the plain copy: a 50M-char id must be refused
    # without first duplicating it (str.__len__ bypasses subclass lies).
    if not 1 <= str.__len__(value) <= 512:
        raise ValueError(f"invalid {name}")
    plain = _plain(value)
    # NFKC-stable only: decomposed "cafe\u0301", Angstrom/Kelvin signs
    # and decomposed Hangul jamo render as the composed identity but
    # stored raw mint a parallel counter/conversation beside it (the
    # mixed-script check folds them away and cannot see the twin).
    # Co (private use) / Cn (noncharacters) render as nothing or a
    # placeholder box, and blank glyphs render as nothing at all: each
    # suffix mints a look-alike twin. An id also needs a visible
    # letter/number/So base — invisible-only, punctuation-only and
    # bare currency/math/modifier-symbol ids ("$", "€", "+", "^":
    # every S category counted before) attest a phantom identity
    # (emoji/Cyrillic/accented/"$100" stay legit).
    # Path/bracket shapes: identity/instance/authorship/erasure refuse
    # ASCII /\\[] plus the central look-alike registry (fraction slash,
    # lenticular brackets...), but this surface checked neither, so
    # "owner/admin" / "[owner]" minted path-like identities and forged
    # rendered "[owner]" headers beside the real counter/conversation.
    if (any(ch.isspace() or ch in "/\\[]"
            or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
            # Box/colon separator twins (central registries): render as
            # "velan|x"/"velan:x" yet keyed a parallel id beside it.
            or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
            or ch in IDENTIFIER_COLON_LOOKALIKES
            # Dash/underscore/apostrophe twins (central registry):
            # "velan"+U+2010+"x" rendered as "velan-x" yet minted a
            # parallel counter/conversation beside it, which identity/
            # instance already refuse (probed 2026-12-16). Honest ASCII
            # "-"/"_"/"'" stay legal.
            or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
            # Pipe/backslash twins (central registry, as gateway/
            # identity/authorship): "a"+U+00A6+"b" rendered as honest
            # "a|b" and U+2216 as a backslash, yet each minted a
            # parallel counter/conversation/turn beside it (probed
            # 2026-12-16). Honest ASCII "|" stays legal; ASCII "\\"
            # is already refused above.
            or ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES for ch in plain)
            # Dot twins likewise ("ep"+U+00B7+"1" beside "ep.1"); the
            # predicate keeps native orthography (Catalan "l·l").
            or has_identifier_dot_lookalike(plain)
            # Non-ASCII Nd digits (central predicate): NFKC-stable,
            # yet int()/re \d parse "turn"+U+0661 as "turn1", so it
            # minted a numeric twin turn/user/conversation beside
            # the ASCII spelling (probed 2026-12-16).
            or has_non_ascii_decimal_digit(plain)
            or any(ch in _BLANK_GLYPHS or ch in _FORMAT_MN
                   or unicodedata.category(ch)
                   in ("Cc", "Cf", "Cs", "Zl", "Zp", "Co", "Cn")
                   for ch in plain)
            or not any(unicodedata.category(ch)[0] in "LN"
                       or unicodedata.category(ch) == "So"
                       for ch in plain)
            or unicodedata.normalize("NFKC", plain) != plain
            or is_mixed_script_identifier(plain)):
        raise ValueError(f"invalid {name}")
    return plain


async def _execute(graphiti, query: str, timeout: float | None = None,
                   **params):
    """One bounded driver query; failure attests nothing, leaks nothing.

    A hung driver used to hang turn allocation, counting, marking and
    finalization forever (the window poll deadline is only checked
    between polls), and a raising driver leaked its raw/forged message
    to the caller. Timeout or driver error is a clean RuntimeError;
    cancellation still propagates.
    """
    # Sync evaluation is caller/driver code too (2026-12-17 probe):
    # a hostile driver/execute_query property or sync raise threw
    # KeyboardInterrupt/SystemExit/custom BaseException verbatim with
    # its secret message past except Exception, and a forged sync
    # CancelledError masqueraded as outer cancellation though no
    # query was attempted. bounded_await only converts BaseException
    # inside the awaitable, so evaluate separately; the await arm
    # below keeps genuine outer cancellation propagating.
    try:
        awaitable = graphiti.driver.execute_query(query, **params)
    except BaseException:
        raise RuntimeError("graph query failed") from None
    try:
        # bounded_await, not wait_for (2026-12-16 probe): a driver
        # swallowing CancelledError hung turn allocation/finalization
        # forever, and one returning after the budget attested its
        # forged/late result as if it had answered in time. The
        # abandoned call is discarded, never attested; a timeout here
        # means the write outcome is unknown, not "did not happen".
        return await bounded_await(
            awaitable,
            QUERY_TIMEOUT_SECONDS if timeout is None else timeout)
    except asyncio.CancelledError:
        raise
    except Exception:
        raise RuntimeError("graph query failed") from None


def _stored_records(result: Any):
    # A list/tuple subclass __iter__ invented rows over empty
    # storage (2026-12-16 probe, late_writes/read_receipts);
    # read the stored container via the base class.
    records = result.records
    if _real_isinstance(records, list):
        return list.__iter__(records)
    if _real_isinstance(records, tuple):
        return tuple.__iter__(records)
    try:
        return iter(records)
    except BaseException:
        # A non-container records value (incl. __class__ spoofs) is
        # unreadable, not a raw TypeError naming the forged type;
        # sync surface, no await point, no genuine cancellation.
        raise RuntimeError("graph query returned unreadable records") from None


def _records(result: Any, maximum: int) -> list:
    """Bounded record list; more than ``maximum`` is corruption, not data."""
    try:
        rows = list(islice(_stored_records(result), maximum + 1))
    except BaseException:
        # Hostile records property / mid-stream iterator threw
        # KeyboardInterrupt/SystemExit/custom BaseException verbatim
        # with its secret (2026-12-17 probe); sync surface, no await
        # point, so no genuine cancellation is swallowed.
        raise RuntimeError("graph query returned unreadable records") from None
    if len(rows) > maximum:
        raise RuntimeError("graph query returned too many records")
    return rows


def _field(record: Any, key: str) -> Any:
    # dict.get unbound: a dict subclass get() must not forge a field value.
    if _real_isinstance(record, dict):
        return dict.get(record, key)
    try:
        return record.get(key)
    except BaseException:
        # Hostile/spoofed record without a working get() is unreadable,
        # never a raw AttributeError/BaseException carrying its secret;
        # sync surface, no await point, no genuine cancellation.
        raise RuntimeError("graph query returned unreadable record") from None


def _require_count(value: Any, name: str, maximum: int | None = None) -> int:
    if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
        raise RuntimeError(f"invalid {name} returned")
    return value


def _require_hash(value: Any, name: str) -> str | None:
    # fullmatch: "$" also matches before a trailing newline, so
    # "a"*64 + "\n" used to certify as a hash.
    if value is None:
        return None
    if (not _real_isinstance(value, str) or str.__len__(value) != 64
            or not _SHA256.fullmatch(_plain(value))):
        raise ValueError(f"invalid {name}")
    return _plain(value)


async def ensure_counter_constraint(graphiti) -> None:
    await _execute(graphiti,
        """
        CREATE CONSTRAINT chat_turn_counter_unique IF NOT EXISTS
        FOR (c:ChatTurnCounter)
        REQUIRE (c.user_id, c.conversation_id) IS UNIQUE
        """
    )
    # Skeleton twin of an existing counter ("owner"/"l1" beside
    # "owner"/"I1") must not mint a parallel counter restarting at
    # turn 1: the folded key is unique, stored spellings verbatim.
    # Legacy counters carry no skeleton_key until their next allocate
    # backfills it (SET below); a twin minted before that backfill
    # still wins the key and the honest allocate then fails closed.
    await _execute(graphiti,
        """
        CREATE CONSTRAINT chat_turn_counter_skeleton_unique IF NOT EXISTS
        FOR (c:ChatTurnCounter)
        REQUIRE c.skeleton_key IS UNIQUE
        """
    )


async def allocate_turn_index(graphiti, user_id: str, conversation_id: str) -> int:
    """Atomically allocate a unique 1-based turn index or fail closed."""
    user_id = _require_id(user_id, "user_id")
    conversation_id = _require_id(conversation_id, "conversation_id")
    await ensure_counter_constraint(graphiti)
    result = await _execute(graphiti,
        """
        MERGE (c:ChatTurnCounter {user_id:$user_id, conversation_id:$conversation_id})
        ON CREATE SET c.value = 0
        SET c.value = c.value + 1, c.skeleton_key = $skeleton_key
        RETURN c.value AS turn_index
        """,
        user_id=user_id,
        conversation_id=conversation_id,
        # NUL join: ids cannot contain it (Cc refused), so the pair
        # key is unambiguous; a skeleton collision only fails closed.
        skeleton_key=_identity_key(user_id) + "\x00"
        + _identity_key(conversation_id),
    )
    rows = _records(result, 1)
    if not rows:
        raise RuntimeError("turn index allocation returned no record")
    # Duplicate counter nodes returning two rows: picking rows[0] silently
    # chose one counter and could reissue an already-used turn index.
    try:
        turn_index = _field(rows[0], "turn_index")
    except BaseException:
        # Hostile row.get BaseException leaked verbatim (2026-12-17).
        raise RuntimeError("turn index allocation returned unreadable record") from None
    # bool is an int subclass: True used to pass as turn 1.
    if type(turn_index) is not int or not 1 <= turn_index <= MAX_TURN_INDEX:
        raise RuntimeError("invalid turn index allocated")
    return turn_index


async def get_conversation_turn_count(graphiti, user_id: str, conversation_id: str) -> int:
    user_id = _require_id(user_id, "user_id")
    conversation_id = _require_id(conversation_id, "conversation_id")
    result = await _execute(graphiti,
        """
        MATCH (e:Episodic {
            episode_kind:'chat_turn', conversation_id:$conversation_id
        })
        WHERE (EXISTS { MATCH (e)-[:STORED_FOR]->(:User {user_id:$user_id}) }
            OR EXISTS { MATCH (:User {user_id:$user_id})-[:AUTHORED]->(e) })
          AND """ + visible_node("e") + """
        RETURN count(e) AS turn_count
        """,
        user_id=user_id,
        conversation_id=conversation_id,
    )
    # int("7")/int(True)/-3 used to pass; int(None) crashed with TypeError.
    # count() always returns exactly one row: zero rows is an unreadable
    # answer, not proof of an empty conversation (false zero).
    rows = _records(result, 1)
    if not rows:
        raise RuntimeError("turn count returned no record")
    try:
        count = _field(rows[0], "turn_count")
    except BaseException:
        # Hostile row.get BaseException leaked verbatim (2026-12-17).
        raise RuntimeError("turn count returned unreadable record") from None
    return _require_count(count, "turn count", MAX_TURN_INDEX)


async def fetch_persisted_turn_window(
    graphiti,
    *,
    user_id: str,
    conversation_id: str,
    end_turn_index: int,
    window_size: int = 10,
    wait_timeout: float = 20.0,
    poll_interval: float = 0.2,
    expected_revision: int | None = None,
) -> list[dict[str, Any]]:
    """Read an exact persisted turn window, waiting briefly for earlier async writes.

    For end_turn_index=20 and window_size=10 the requested range is 11..20.
    An incomplete window is returned only after timeout; callers should not build
    a summary from it.
    """
    user_id = _require_id(user_id, "user_id")
    conversation_id = _require_id(conversation_id, "conversation_id")
    # bool/float/str indices and window_size<=0 produced nonsense ranges;
    # wait_timeout=inf or poll_interval=nan polled forever.
    if type(end_turn_index) is not int or not 1 <= end_turn_index <= MAX_TURN_INDEX:
        raise ValueError("invalid end_turn_index")
    if type(window_size) is not int or not 1 <= window_size <= 1000:
        raise ValueError("invalid window_size")
    if (type(wait_timeout) not in (int, float) or not math.isfinite(wait_timeout)
            or not 0 <= wait_timeout <= 3600):
        raise ValueError("invalid wait_timeout")
    if (type(poll_interval) not in (int, float) or not math.isfinite(poll_interval)
            or not 0 < poll_interval <= 60):
        raise ValueError("invalid poll_interval")
    if expected_revision is not None and (type(expected_revision) is not int or not 0 <= expected_revision <= MAX_TURN_INDEX):
        raise ValueError("invalid expected_revision")
    start_turn_index = max(1, end_turn_index - window_size + 1)
    expected_count = end_turn_index - start_turn_index + 1
    deadline = monotonic() + float(wait_timeout)

    query = """
    MATCH (e:Episodic {
        episode_kind:'chat_turn', conversation_id:$conversation_id
    })
    WHERE (EXISTS { MATCH (e)-[:STORED_FOR]->(:User {user_id:$user_id}) }
        OR EXISTS { MATCH (:User {user_id:$user_id})-[:AUTHORED]->(e) })
      AND e.turn_index >= $start_turn_index
      AND e.turn_index <= $end_turn_index
      AND """ + visible_node("e") + """
      AND ($expected_revision IS NULL OR
          (e.chat_finalized=true AND e.chat_erasure_revision <= $expected_revision))
    RETURN e.uuid AS uuid,
           coalesce(e.content, e.episode_body, '') AS content,
           e.turn_index AS turn_index
    ORDER BY e.turn_index ASC
    """

    while True:
        # One poll query is bounded by the wait deadline (0.5s floor so a
        # wait_timeout=0 read still gets its single attempt): a hung
        # driver used to hang past the deadline forever. A failed poll
        # is an incomplete window, never a certified one.
        poll_timeout = min(QUERY_TIMEOUT_SECONDS,
                           max(0.5, deadline - monotonic()))
        try:
            result = await _execute(
                graphiti, query, timeout=poll_timeout,
                user_id=user_id,
                conversation_id=conversation_id,
                start_turn_index=start_turn_index,
                end_turn_index=end_turn_index,
                expected_revision=expected_revision,
            )
        except RuntimeError:
            result = None
        # Drop malformed rows instead of certifying them as a summary source:
        # non-string uuid/content or bool turn_index can never be exact.
        # Conflicting duplicates must not be first-row-wins: ORDER BY
        # turn_index leaves tie order arbitrary, so a corrupt/forged node
        # sharing an index (or a uuid reused at another index) used to
        # shadow the real turn and a summary was built from forged text.
        # Exact duplicate rows are one turn; any conflict poisons its
        # index/uuid for this poll, so the window stays honestly
        # incomplete. The scan does not break early when the window
        # fills: a conflicting row may sit after the filling row.
        by_index: dict[int, dict[str, Any]] = {}
        conflicted: set[int] = set()
        uuid_index: dict[str, int] = {}
        # Skeleton key -> index: twin uuids ("l1" at 1, "I1" at 2)
        # certified a complete window of two visually identical
        # turns; a twin at another index poisons both, like an exact
        # uuid reused at another index (probed 2026-12-16).
        skeleton_index: dict[str, int] = {}
        overflow = False
        # Bounded scan per poll; a hostile row (get() raising, lying str
        # subclass, look-alike uuid, megabyte body) is dropped alone and
        # must not kill the poll or leak its message into the caller.
        # One row past the cap proves overflow: unscanned rows could hide
        # a conflict, so an overflowed window certifies nothing.
        try:
            scanned = islice(_stored_records(result), MAX_WINDOW_ROWS_SCANNED + 1)
        except BaseException:
            scanned = iter(())
        scanned_count = 0
        scanned_iter = iter(scanned)
        while True:
            try:
                record = next(scanned_iter)
            except StopIteration:
                break
            except BaseException:
                # Hostile record stream threw BaseException mid-scan
                # (2026-12-17 probe): the unscanned tail could hide a
                # conflict, so like overflow this certifies nothing.
                overflow = True
                break
            scanned_count += 1
            if scanned_count > MAX_WINDOW_ROWS_SCANNED:
                overflow = True
                break
            try:
                index = _field(record, "turn_index")
                raw_uuid = _field(record, "uuid")
                raw_content = _field(record, "content")
                if (type(index) is not int
                        or not start_turn_index <= index <= end_turn_index
                        or not (raw_content is None
                                or _real_isinstance(raw_content, str))
                        or (_real_isinstance(raw_content, str)
                            and str.__len__(raw_content) > MAX_TURN_CONTENT_CHARS)):
                    continue
                uuid = _require_id(raw_uuid, "turn uuid")
                content = _plain(raw_content) if raw_content else ""
            except BaseException:
                # Hostile row.get BaseException killed the poll and
                # leaked its secret (2026-12-17 probe); drop the row.
                continue
            if index in conflicted:
                continue
            existing = by_index.get(index)
            if existing is not None:
                if existing["uuid"] != uuid or existing["content"] != content:
                    conflicted.add(index)
                    del by_index[index]
                continue
            other = uuid_index.get(uuid)
            if other is not None and other != index:
                conflicted.update((index, other))
                by_index.pop(other, None)
                continue
            skeleton = _identity_key(uuid)
            twin = skeleton_index.get(skeleton)
            if twin is not None and twin != index:
                conflicted.update((index, twin))
                by_index.pop(twin, None)
                continue
            uuid_index[uuid] = index
            skeleton_index[skeleton] = index
            by_index[index] = {
                "uuid": uuid,
                "content": content,
                "turn_index": index,
            }
        if overflow:
            by_index = {}
        turns = [by_index[index] for index in sorted(by_index)]
        if len(turns) == expected_count and [turn["turn_index"] for turn in turns] == list(range(start_turn_index, end_turn_index + 1)) and len({_identity_key(turn["uuid"]) for turn in turns}) == expected_count:
            return turns
        if monotonic() >= deadline:
            _safe_log(
                "warning",
                "Persisted summary window incomplete: conversation=%s expected=%d got=%d range=%d-%d",
                conversation_id,
                expected_count,
                len(turns),
                start_turn_index,
                end_turn_index,
            )
            return turns
        await asyncio.sleep(min(float(poll_interval), max(0.0, deadline - monotonic())))


async def mark_turns_summarized(
    graphiti,
    *,
    turn_uuids: list[str],
    summary_uuid: str,
) -> int:
    # A bare string used to reach Cypher as $turn_uuids (IN over a string),
    # and garbage items/empty summary_uuid marked turns summarized by nobody.
    if type(turn_uuids) is not list or len(turn_uuids) > 10000:
        raise ValueError("invalid turn_uuids")
    turn_uuids = list(dict.fromkeys(_require_id(u, "turn uuid") for u in turn_uuids))
    summary_uuid = _require_id(summary_uuid, "summary_uuid")
    # Exact duplicates above are one turn (honest); skeleton twins
    # ("l1"+"I1") are two spellings rendering as one turn, and a
    # summary twin of a turn bypassed the exact self-mark guard.
    turn_keys = {_identity_key(u) for u in turn_uuids}
    if len(turn_keys) != len(turn_uuids):
        raise ValueError("turn_uuids contain skeleton twins")
    if _identity_key(summary_uuid) in turn_keys:
        raise ValueError("summary cannot mark itself as a turn")
    if not turn_uuids:
        return 0
    # Marking used to match any Episodic by uuid alone: an erased,
    # quarantined or another user's turn could be marked summarized by a
    # summary that does not even exist. Fail closed instead: the summary
    # must be a finalized, visible chat_summary stored for a user, each
    # turn must be a finalized, visible chat_turn of the same
    # conversation/group/user, and the summary must already name the turn
    # in summarized_turns. Legacy summaries without that contract are
    # refused here; finalize_chat_episode marks its own sources atomically.
    result = await _execute(graphiti,
        """
        MATCH (s:Episodic {uuid:$summary_uuid})-[:STORED_FOR]->(u:User)
        WHERE s.episode_kind='chat_summary'
          AND s.chat_finalized=true
          AND """ + visible_node("s") + """
        MATCH (e:Episodic)
        WHERE e.uuid IN $turn_uuids
          AND e.episode_kind='chat_turn'
          AND e.conversation_id=s.conversation_id
          AND e.group_id=s.group_id
          AND e.chat_finalized=true
          AND e.uuid IN coalesce(s.summarized_turns, [])
          AND EXISTS { MATCH (e)-[:STORED_FOR]->(u) }
          AND """ + visible_node("e") + """
        SET e.summarized = true,
            e.summary_uuid = $summary_uuid
        RETURN count(e) AS updated
        """,
        turn_uuids=turn_uuids,
        summary_uuid=summary_uuid,
    )
    # count(e) always returns one row; zero rows means the write outcome
    # is unknown, not "nothing was marked" (false zero after a write).
    rows = _records(result, 1)
    if not rows:
        raise RuntimeError("updated count returned no record")
    try:
        updated = _field(rows[0], "updated")
    except BaseException:
        # Hostile row.get BaseException leaked verbatim (2026-12-17).
        raise RuntimeError("updated count returned unreadable record") from None
    return _require_count(updated, "updated count", len(turn_uuids))


# New chat writes use STORED_FOR, not owner authorship. Legacy AUTHORED links
# remain readable outside quarantine; no retrospective attribution is inferred.
_CHAT_FIELDS = {
    "chat_turn": {
        "episode_kind", "conversation_id", "turn_index", "is_correction",
        "summarized", "recall_derived", "recall_context_sha256",
        "recall_query_sha256", "recall_source_ids", "recall_guard_authoritative",
    },
    "chat_summary": {
        "episode_kind", "conversation_id", "covers_turns", "summarized_turns",
        "provenance_id", "provenance_activity", "provenance_agent",
        "payload_sha256", "derived_source_ids",
    },
}
# context_guard.recall_guard_fields states when it capped the source ids. The
# contract refused that key, so no live chat turn was ever finalized. Optional:
# a caller with nothing capped may leave it out, but it is never dropped.
_CHAT_OPTIONAL_FIELDS = {
    "chat_turn": {"recall_source_ids_truncated"},
    "chat_summary": set(),
}


async def finalize_chat_episode(
    graphiti, *, episode_uuid: str, user_id: str, group_id: str,
    expected_state: tuple[int, bool], metadata: dict,
) -> None:
    """Atomically admit exact raw chat episode and metadata at its original fence.

    The upstream add_episode transaction is separate. A denied finalization
    cannot certify a raw write. Summary sources are checked and marked in the
    same transaction; no content lookup or inferred author identity is used.
    """
    if not _real_isinstance(metadata, dict):
        raise ValueError("invalid chat metadata contract")
    # Rebuild from stored items: a dict subclass get() forged
    # episode_kind="chat_turn" over a stored "evil", and the original
    # object was sent verbatim (e += $metadata), certifying the forgery.
    # The sanitised copy also closes mutation during the await below:
    # what was validated is exactly what is written.
    metadata = {_plain(k) if _real_isinstance(k, str) else k: v
                for k, v in dict.items(metadata)}
    kind = metadata.get("episode_kind")
    if _real_isinstance(kind, str):
        kind = _plain(kind)
        metadata["episode_kind"] = kind
    if (kind not in _CHAT_FIELDS
            or set(metadata) - _CHAT_OPTIONAL_FIELDS[kind] != _CHAT_FIELDS[kind]):
        raise ValueError("invalid chat metadata contract")
    episode_uuid = _require_id(episode_uuid, "episode_uuid")
    user_id = _require_id(user_id, "user_id")
    group_id = _require_id(group_id, "group_id")
    metadata["conversation_id"] = _require_id(
        metadata["conversation_id"], "conversation_id")
    if type(expected_state) not in (tuple, list) or len(expected_state) != 2:
        raise ValueError("invalid erasure state")
    revision, quarantined = expected_state
    if (type(revision) is not int or not 0 <= revision <= MAX_TURN_INDEX
            or type(quarantined) is not bool):
        raise ValueError("invalid erasure state")
    sources = []
    covers_start = covers_end = None
    if kind == "chat_summary":
        raw_sources = metadata["summarized_turns"]
        derived = metadata["derived_source_ids"]
        if type(raw_sources) is not list or len(raw_sources) != 10:
            raise ValueError("summary requires ten exact distinct source UUIDs")
        # Bounded exact ids, same rule as every other identity here:
        # unbounded/control-char source ids reached Cypher verbatim.
        sources = [_require_id(source, "source uuid") for source in raw_sources]
        # Skeleton-distinct, not only exact: twin sources attested
        # one turn twice, and an episode twin of a source bypassed
        # the exact own-source guard (probed 2026-12-16).
        if (len({_identity_key(s) for s in sources}) != 10
                or type(derived) is not list
                or len(derived) != 10
                or [_require_id(d, "source uuid") for d in derived] != sources):
            raise ValueError("summary requires ten exact distinct source UUIDs")
        if _identity_key(episode_uuid) in {_identity_key(s) for s in sources}:
            raise ValueError("summary cannot be its own source")
        metadata["summarized_turns"] = list(sources)
        metadata["derived_source_ids"] = list(sources)
    elif (type(metadata["turn_index"]) is not int
          or not 1 <= metadata["turn_index"] <= MAX_TURN_INDEX):
        raise ValueError("invalid turn index")
    elif metadata["recall_guard_authoritative"] is not False:
        raise ValueError("recall metadata cannot grant authority")
    # Field values were written verbatim (e += $metadata): "yes"/123/"zz"
    # booleans, hashes and a bare-string recall_source_ids (read back by
    # erasure lineage as a list of characters) all certified as exact.
    if kind == "chat_turn":
        for flag in ("is_correction", "summarized", "recall_derived",
                     "recall_source_ids_truncated"):
            if type(metadata.get(flag, False)) is not bool:
                raise ValueError(f"invalid {flag}")
        metadata["recall_context_sha256"] = _require_hash(
            metadata["recall_context_sha256"], "recall_context_sha256")
        metadata["recall_query_sha256"] = _require_hash(
            metadata["recall_query_sha256"], "recall_query_sha256")
        raw_source_ids = metadata["recall_source_ids"]
        if type(raw_source_ids) is not list or len(raw_source_ids) > 1000:
            raise ValueError("invalid recall_source_ids")
        source_ids = [_require_id(sid, "recall source id")
                      for sid in raw_source_ids]
        # Skeleton-distinct, not only exact (twin recall sources
        # attested one source twice, probed 2026-12-16).
        if len({_identity_key(s) for s in source_ids}) != len(source_ids):
            raise ValueError("invalid recall_source_ids")
        # Self-derived recall is cyclic lineage: erasure/derivation
        # walks would chase the turn through itself; a skeleton twin
        # of the episode is the same cycle in another spelling.
        if _identity_key(episode_uuid) in {_identity_key(s) for s in source_ids}:
            raise ValueError("chat turn cannot be its own recall source")
        metadata["recall_source_ids"] = source_ids
        # A turn is born unsummarized: summarized=true at finalize claims
        # a summary that does not exist (marking happens only through a
        # summary's own finalization / mark_turns_summarized binding).
        if metadata["summarized"] is not False:
            raise ValueError("chat turn cannot be born summarized")
        # Not recall-derived yet carrying recall sources/context hash is
        # provenance that contradicts itself (the honest producer,
        # context_guard.recall_guard_fields, never emits it; a query
        # hash alone may exist without derivation and stays allowed).
        if metadata["recall_derived"] is False and (
                source_ids or metadata["recall_context_sha256"] is not None
                or metadata.get("recall_source_ids_truncated", False)):
            raise ValueError("recall metadata contradicts recall_derived")
        # Mirror direction (probed 2026-12-17): derived=True with no
        # context hash, or the empty-context digest, attested recall
        # that never happened -- the honest producer sets derived only
        # over a real non-empty context digest. Source ids may still
        # be [] (inert/over-cap filtering), so only the hash is due.
        if metadata["recall_derived"] is True and (
                metadata["recall_context_sha256"] is None
                or metadata["recall_context_sha256"]
                == _EMPTY_CONTEXT_SHA256):
            raise ValueError("recall metadata contradicts recall_derived")
    else:
        # Bound the digit count before int(): a 5000-digit covers_turns
        # crashed on Python's int-conversion limit instead of a clean
        # contract refusal, and no real turn index needs 19 digits.
        # fullmatch: "$" let "11-20\n" certify as a covers range.
        covers = (_COVERS.fullmatch(_plain(metadata["covers_turns"]))
                  if _real_isinstance(metadata["covers_turns"], str)
                  and str.__len__(metadata["covers_turns"]) <= 39 else None)
        if covers is None:
            raise ValueError("invalid covers_turns")
        covers_start, covers_end = int(covers.group(1)), int(covers.group(2))
        if covers_end - covers_start != 9 or covers_end > MAX_TURN_INDEX:
            raise ValueError("invalid covers_turns")
        metadata["covers_turns"] = _plain(metadata["covers_turns"])
        for label in ("provenance_id", "provenance_activity", "provenance_agent"):
            metadata[label] = _require_id(metadata[label], label)
        # A summary without a payload hash is not provenance: None used
        # to certify exactly like a real hash.
        if metadata["payload_sha256"] is None:
            raise ValueError("invalid payload_sha256")
        metadata["payload_sha256"] = _require_hash(
            metadata["payload_sha256"], "payload_sha256")

    await ensure_erasure_constraints(graphiti)
    result = await _execute(graphiti,
        LOCK_ERASURE_CONTROL + """ WHERE coalesce(gate.revision,0)=$revision
        MATCH (e:Episodic {uuid:$uuid})
        WHERE e.group_id=$group_id AND e.source_description='chat'
          AND coalesce(e.deleted,false)=false
          AND coalesce(e.erasure_quarantined,false)=false
          AND coalesce(e.chat_finalized,false)=false
          AND (e.origin_class IS NULL OR e.origin_class='agent_derived')
          AND NOT EXISTS { MATCH (:FractalErasure {target_uuid:e.uuid}) }
          AND NOT EXISTS { MATCH (:User)-[:AUTHORED]->(e) }
          AND NOT EXISTS { MATCH (e)-[:STORED_FOR]->(:User) }
        WITH collect(e) AS matches
        WHERE size(matches)=1
        WITH matches[0] AS e
        OPTIONAL MATCH (source:Episodic)
        WHERE source.uuid IN $sources
          AND source.group_id=$group_id
          AND source.episode_kind='chat_turn'
          AND source.conversation_id=$conversation_id
          AND source.chat_finalized=true AND source.chat_erasure_revision <= $revision
          AND """ + visible_node("source") + """
          AND EXISTS { MATCH (source)-[:STORED_FOR]->(:User {user_id:$user_id}) }
        WITH e,collect(source) AS source_nodes
        WHERE size(source_nodes)=size($sources)
          AND all(id IN $sources WHERE single(n IN source_nodes WHERE n.uuid=id))
          AND ($covers_start IS NULL OR all(i IN range(0, 9) WHERE
              single(n IN source_nodes
                     WHERE n.uuid=$sources[i] AND n.turn_index=$covers_start+i)))
        SET e += $metadata,
            e.origin_class='agent_derived',
            e.authoritative_fact=false,
            e.chat_erasure_revision=$revision,
            e.chat_finalized=true
        MERGE (u:User {user_id:$user_id})
        MERGE (e)-[:STORED_FOR]->(u)
        FOREACH (source IN source_nodes |
            SET source.summarized=true, source.summary_uuid=e.uuid)
        WITH e
        OPTIONAL MATCH (e)-[:MENTIONS]->(n:Entity)
        FOREACH (_ IN CASE WHEN n IS NULL THEN [] ELSE [1] END |
            SET n.has_non_owner_source=true)
        RETURN DISTINCT e.uuid AS uuid
        """,
        uuid=episode_uuid, user_id=user_id, group_id=group_id,
        revision=revision, metadata=metadata,
        conversation_id=metadata["conversation_id"], sources=sources,
        # covers_turns was only shape-checked: sources from turns
        # 100-109 could certify a summary claiming to cover 1-10.
        # The query now requires source[i] to be turn covers_start+i.
        covers_start=covers_start,
    )
    try:
        rows = _records(result, 1)
        admitted = _field(rows[0], "uuid") if rows else None
    except BaseException:
        admitted = None
    if not _real_isinstance(admitted, str) or _plain(admitted) != episode_uuid:
        raise ErasureFenceChanged("chat finalization not admitted at original erasure state")
