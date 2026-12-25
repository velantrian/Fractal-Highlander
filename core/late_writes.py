"""Writes whose outcome is unknown while an erasure happens (case 1 of the final review of #58).

``Graphiti.add_episode`` is one long call (previous episodes -> model -> database writes). The reply
can be lost after the database already changed: a timeout, a rate-limit error raised after the
commit, a dropped connection, a process that dies. If an erasure landed in the meantime, the
objects the call created or changed are unknown, so they cannot be marked and the group cannot be
declared safe.

Rules implemented here (all of them survive a process restart, because they are derived from
durable records, not from memory):

* every model-assisted write leaves a durable attempt record before it calls Graphiti: the ingest
  claim (``write_attempted_at`` + ``erasure_revision``) or, for chat, ``FractalChatWriteAttempt``;
* an attempt that is not settled and is older than an erasure (its snapshot revision < the
  erasure's revision) pauses model-assisted writes in its group (``require_group_writable``) and
  keeps that erasure's event open (``_close_event``) - automatic resumption is impossible;
* what is known (the episode UUID was recorded) is contained with ``mark_late_write``;
* what is unknown is settled only by an explicit decision with evidence
  (``core.settlement.settle_unsettled_write``): ``no_write`` (verified that nothing landed) or ``contained`` (the
  episodes that landed are named and are marked here). Retrying with ``add_episode(uuid=...)`` is
  not a way to complete it: in graphiti_core 0.29.3 that call reprocesses an existing episode node
  from the body passed now (new model calls, derived objects created again, stored content and
  name unchanged) and raises NodeNotFoundError for an unknown UUID (see
  tests/integration/test_ambiguous_late_write.py).
"""
from __future__ import annotations

import asyncio
import logging
import unicodedata
from itertools import islice
from uuid import uuid4

from neo4j import Record as _Neo4jRecord

from core.cancellation import cancel_requests
from core.driver_bounds import bounded_await
from core.erasure_guard import (
    LOCK_ERASURE_CONTROL, UNSETTLED_CHAT, UNSETTLED_INGEST, ErasureFenceChanged,
    ensure_erasure_constraints, ingest_crosses_erasure, recall_group_hold,
)
from core.text_utils import (
    FORMAT_MN_GLYPHS,
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    safe_type_name,
    IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES, IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES, has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit, is_mixed_script_identifier,
)


logger = logging.getLogger(__name__)


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, 17/17) escaped verbatim
    # with its message through the local `log` and inline
    # logging.getLogger(__name__) sites -- breaking the "Never raises"
    # promise of finish_chat_attempts and aborting containment sweeps
    # mid-way. Same guard as core.embeddings/api.jobs/simple_chat_agent.
    # The logger call itself is sync with no await point, so no genuine
    # cancellation is swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001 - log never masks outcome
        pass


_MAX_ROWS = 10_000


class _Rows(list):
    """Driver rows; ``truncated`` is True when the cap cut the result.

    A list subclass so every existing caller (len/iteration/indexing)
    is unchanged, but the cap is no longer silent: diagnostics and
    containment propagate the flag instead of attesting completeness.
    """

    truncated = False


class _ContainResult(dict):
    """{"contained": n} plus a ``truncated`` attribute (see _Rows)."""

    truncated = False

# Mc viramas / musical stems render as nothing after a base letter.
# Refuse them explicitly in _require_id: relying on
# is_mixed_script_identifier saved identity only while the virama's
# script differed from the word's.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


# Every driver query in this module (and core.settlement, which imports
# _rows) goes through the bounded boundary below: the raw execute_query
# was unbounded (2026-12-16 probe) -- a hanging driver hung the erasure
# fence/settlement forever, a driver-raised TimeoutError leaked its
# bolt URI with credentials and masqueraded as budget expiry, and a
# self-cancelling driver masqueraded as the caller being cancelled.
# 180s matches the other driver boundaries (core.erasure_guard._execute).
# A timed-out mutation (several _rows callers SET settlement state) is
# "unknown, reconcile" -- the attempt stays unsettled and the next
# sweep retries idempotently -- never "did not happen".
_DRIVER_TIMEOUT_S = 180.0


def _real_isinstance(value, types) -> bool:
    # Real type only: isinstance() consults a hostile __class__ property,
    # which raised RuntimeError/KeyboardInterrupt/SystemExit with a secret
    # verbatim through _genuine_cancellation and _rows (2026-12-17 probe,
    # 11/16); a __class__=list/tuple spoof crashed base-class reads raw.
    # Honest subclasses still pass and are read via the base class.
    return issubclass(type(value), types)


def _class_claim_is_real(value) -> bool:
    # Generic-stream arm guard (mirror of core/read_receipts): an
    # object whose __class__ claim raises or disagrees with its real
    # type must not fall through to its inventing __iter__ and attest
    # settlement rows it never stored (2026-12-17 probe: claim=str
    # invented a row). Honest generators claim their real type.
    try:
        return value.__class__ is type(value)
    except BaseException:
        return False


def _genuine_cancellation(exc: BaseException) -> bool:
    """True only for the caller's own cancellation, not a forged one
    raised by driver/caller code (which must not masquerade as it)."""
    if not _real_isinstance(exc, asyncio.CancelledError):
        return False
    current = asyncio.current_task()
    return current is not None and cancel_requests(current) > 0


async def _rows(graphiti, cypher: str, **params) -> list[dict]:
    # Bounded consumption: a broken/endless records iterable must not hang
    # the erasure fence in a sync loop no outer timeout can interrupt.
    def _failed():
        # Driver messages can carry the bolt URI and credentials; the
        # failure attests nothing and leaks nothing.
        return RuntimeError("late-write driver query failed")

    try:
        # Evaluating the call itself is driver code too: a synchronous
        # raise (even TimeoutError) is a driver error, not budget expiry.
        awaitable = graphiti.driver.execute_query(cypher, **params)
    except BaseException as exc:  # noqa: BLE001 - driver surface, incl. properties
        if _genuine_cancellation(exc):
            raise
        raise _failed() from None
    try:
        result = await bounded_await(awaitable, _DRIVER_TIMEOUT_S)
    except asyncio.CancelledError as exc:
        # bounded_await already un-masquerades a self-cancelling driver.
        if _genuine_cancellation(exc):
            raise
        raise _failed() from None
    except TimeoutError:
        raise RuntimeError("late-write driver query timed out") from None
    except BaseException:  # noqa: BLE001
        raise _failed() from None
    try:
        # Separate arm: a records property raising TimeoutError/
        # CancelledError/BaseException is malformed driver output,
        # not budget expiry or the caller's cancellation.
        records = result.records
    except BaseException as exc:  # noqa: BLE001
        if _genuine_cancellation(exc):
            raise
        raise _failed() from None
    # A dict/str records container iterates keys/characters, and a junk
    # record (str/list of pairs) would forge a row or crash dict() with a
    # driver-shaped message. Malformed driver output fails closed, cleanly.
    if records is None or _real_isinstance(records, (str, bytes, dict)):
        raise ValueError("malformed driver records")
    # A list/tuple subclass __iter__ invented a settlement row over
    # empty storage (2026-12-16 probe); read the stored container
    # via the base class, as recall_telemetry._bounded_records does.
    if _real_isinstance(records, list):
        records = list.__iter__(records)
    elif _real_isinstance(records, tuple):
        records = tuple.__iter__(records)
    elif not _class_claim_is_real(records):
        raise ValueError("malformed driver records")
    rows = _Rows()
    # One past the cap distinguishes "exactly at the cap, exhausted"
    # from silent truncation.
    try:
        yield_rows = list(islice(records, _MAX_ROWS + 1))
    except BaseException as exc:  # noqa: BLE001 - hostile records stream
        if _genuine_cancellation(exc):
            raise
        raise ValueError("malformed driver records") from None
    for r in yield_rows:
        if len(rows) >= _MAX_ROWS:
            rows.truncated = True
            break
        # The live neo4j Record *is* a tuple subclass (and a Mapping), so
        # the pair-sequence refusal below rejected every real row: no
        # settlement could ever be recorded against a live database.
        # Exact type identity only, as in layers/l3_fractal: a forged
        # tuple subclass stays refused.
        if type(r) is not _Neo4jRecord and (
                r is None or _real_isinstance(
                    r, (str, bytes, list, tuple, set, frozenset))):
            raise ValueError("malformed driver record")
        try:
            row = dict(r)
        except BaseException as exc:  # noqa: BLE001 - hostile row mapping
            if _genuine_cancellation(exc):
                raise
            raise ValueError("malformed driver record") from None
        # A str-subclass key with a forged hash/eq could answer row.get("id")
        # for a column the driver never returned; keys must be exact strings.
        if any(type(k) is not str for k in row):
            raise ValueError("malformed driver record")
        rows.append(row)
    return rows


# Visual-twin identity (same registries as Observer/access_gate/
# recall_telemetry): _require_id refuses mixed-script ids, but two pure
# spellings ("l1"/"I1", Latin "ace"/Cyrillic "асе") each pass alone and
# render as one event, so a driver row attested two reopened erasures
# where a reader sees one. Upper folds before casefold (В/B, Η/H);
# same-script l/I/1 and O/0 fold; S/5, Z/2, B/8, rn/m, cl/d stay distinct.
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


_SETTLEMENTS = frozenset({"completed", "contained"})


def _require_id(value, field: str) -> str:
    """Identifiers written to durable records must be real non-empty strings.

    An empty/whitespace/non-string id would create a record nothing can
    settle or contain later, silently pausing (or failing to pause) a group.
    """
    # Exact identity, never cleaned into a different one: " g ", "g\u200b"
    # or a bidi twin would record the attempt under a group/attempt no
    # erasure or settlement ever matches, so the real group would not pause
    # (fail-open). Refusing before the write keeps the fence honest.
    # Same policy as erasure_scope._inert_id: a str subclass can lie about
    # len/strip/eq, and VS/CGJ/enclosing marks, NFKC-unstable forms
    # (fullwidth, NFD combining) and mixed-script homoglyphs are a second
    # identity for the same visible id — the hold check on the twin group
    # misses the real group's hold and the write is admitted (fail-open),
    # while mark_late_write later refuses the twin and containment strands.
    # Blank/private-use/noncharacter glyphs (braille blank, object
    # replacement, Hangul/Khmer fillers, Co, Cn) render as nothing or a
    # placeholder: "personal"+U+2800 is a parallel group that reads as the
    # real one, so its hold check misses and containment strands. An id
    # with no letter/digit at all ("///", "...") is likewise not an
    # identity anything can settle by.
    if (
        type(value) is not str
        or not 1 <= len(value) <= 512
        or value != value.strip()
        or any(ch.isspace() or unicodedata.category(ch) in
               {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp", "Me"}
               for ch in value)
        # Egyptian full/half blank + musical null notehead render as
        # nothing (centre text_utils set): "personal"+U+13441 was a
        # parallel group whose hold check misses the real group.
        or any(ch in "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\uffa0\ufffc"
               "\U00013441\U00013442\U0001d159"
               or ch in _MC_VIRAMAS
               or "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef"
               for ch in value)
        or not any(unicodedata.category(ch)[0] in "LN" for ch in value)
        or unicodedata.normalize("NFKC", value) != value
        or is_mixed_script_identifier(value)
        # Path/bracket twins (central registry, same refusal as erasure /
        # authorship / ingest for the same group ids): "personal<U+2044>x"
        # recorded the attempt under a group rendering as "personal/x",
        # U+3010/U+3011 forged "[personal]"; its hold check misses the
        # real group and the write is admitted (fail-open).
        or any(ch in "/\\[]" or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
            # Box/colon separator twins (central registries): render as
            # "velan|x"/"velan:x" yet keyed a parallel id beside it.
            or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
            or ch in IDENTIFIER_COLON_LOOKALIKES
            # Dash/underscore/apostrophe and pipe/backslash separator
            # twins (central registries, whole): "personal\u2010x",
            # "personal\u00a6x", "personal\u02cdx", "personal\u02bcx"
            # and "personal\u2216x" each keyed a parallel group beside
            # the honest spelling; format-Mn glyphs render as nothing.
            or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
            or ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
            or ch in FORMAT_MN_GLYPHS
               for ch in value)
        # Dot twins outside their native context ("personal\u00b7x")
        # and non-ASCII decimal digits ("personal\u0661", parsed by
        # int()/re as the ASCII number) are parallel identities too.
        or has_identifier_dot_lookalike(value)
        or has_non_ascii_decimal_digit(value)
    ):
        raise ValueError(f"{field} must be an exact non-empty identifier")
    return value


def _attests(value, expected: str) -> bool:
    """A driver row attests this id only as the exact plain string.

    A str subclass with a lying __eq__ would attest settlement/containment
    of an attempt the update never touched — a false proof the group may
    resume."""
    return type(value) is str and value == expected


def _require_revision(value, field: str = "erasure_revision") -> int:
    # Exact int: an int subclass can lie in comparisons (10**30 passing a
    # <= 10**12 check) and be stored/compared as a different revision.
    if type(value) is not int or not 0 <= value <= 10**12:
        raise ValueError(f"{field} must be a bounded non-negative int")
    return value


def _valid_id(value) -> bool:
    try:
        _require_id(value, "id")
    except ValueError:
        return False
    return True


def _diagnostic_token(value, field: str) -> None:
    """A diagnostic state/timestamp attests only as an exact visible token.

    The old category list let punctuation-only ("..."), combining-only,
    variation-selector and blank-glyph twins ("OPEN"+U+FE0F, U+3164) and
    padded/empty attempted_at through: settlement diagnostics then showed
    a blocker state/time no reader can inspect, or a twin of the real
    state. State words and ISO timestamps are exact tokens, so they get
    the same identity policy as ids, capped at diagnostic length.
    """
    if type(value) is not str or not 1 <= len(value) <= 64:
        raise ValueError(f"malformed unsettled-write {field}")
    # Fast path: plain ASCII state/ISO tokens need no Unicode tables
    # (~179us/call for a timestamp through the full identity policy).
    if value.isascii() and value[0].isalnum() and all(
            ch.isalnum() or ch in "_-.:+TZ" for ch in value):
        return
    try:
        _require_id(value, field)
    except ValueError:
        raise ValueError(f"malformed unsettled-write {field}") from None


def _event_ids(value) -> list[str]:
    """Event ids from a driver row: exact list/tuple of exact ids, deduped.

    A bare string is not a list of ids, and an empty/twin/duplicate entry
    must not be attested as a reopened erasure. Anything else is malformed
    driver output and fails loudly instead of reporting "none held"."""
    if (type(value) is not list and type(value) is not tuple) \
            or len(value) > _MAX_ROWS:
        raise ValueError("malformed event id list")
    out: list[str] = []
    seen: dict[str, str] = {}
    for item in value:
        _require_id(item, "event_id")
        key = _identity_key(item)
        prior = seen.get(key)
        if prior is None:
            seen[key] = item
            out.append(item)
        elif prior != item:
            # Distinct spellings rendering as one event: malformed
            # attestation, fail closed (exact repeats still dedupe).
            raise ValueError("malformed event id list")
    return out


# --- chat attempts ----------------------------------------------------------------------------

async def begin_chat_write_attempt(graphiti, *, group_id: str, expected_revision: int, persist_id: str,
                                   body_sha256: str | None = None) -> str:
    """Record, before add_episode, that this chat write is about to reach Graphiti.

    Admitted only at the revision the caller observed (the chat path is fenced globally); the
    record carries that revision, which is what makes an erasure that comes later "newer"."""
    _require_id(group_id, "group_id")
    _require_id(persist_id, "persist_id")
    _require_revision(expected_revision, "expected_revision")
    if body_sha256 is not None and not (
        type(body_sha256) is str
        and len(body_sha256) == 64
        and all(c in "0123456789abcdef" for c in body_sha256)
    ):
        raise ValueError("body_sha256 must be a lowercase hex sha256 digest or None")
    await ensure_erasure_constraints(graphiti)
    attempt_id = str(uuid4())
    rows = await _rows(graphiti, LOCK_ERASURE_CONTROL + """
        WHERE coalesce(gate.revision,0) = $rev
          AND NOT """ + recall_group_hold("$g") + """
        CREATE (a:FractalChatWriteAttempt {attempt_id:$id, group_id:$g, state:'OPEN', persist_id:$p, body_sha256:$sha,
                                           erasure_revision:coalesce(gate.revision,0), started_at:datetime()})
        RETURN a.attempt_id AS id""", rev=expected_revision, id=attempt_id, g=group_id, p=persist_id, sha=body_sha256)
    # One row is not admission unless it is this attempt: a row naming a
    # different attempt would let the write proceed with no durable record
    # under the id the caller will settle/contain by.
    if len(rows) != 1 or not _attests(rows[0].get("id"), attempt_id):
        raise ErasureFenceChanged("chat write not admitted: the erasure revision changed")
    return attempt_id


async def record_chat_attempt_episode(graphiti, attempt_id: str, episode_uuid: str) -> bool:
    """Attach the landed episode UUID to an OPEN attempt; True if recorded.

    Only the first UUID counts: a settled attempt is closed history, and a
    different second UUID for the same attempt is a conflict, not an
    overwrite — containment must mark the episode that actually landed.
    Re-recording the same UUID is idempotent.
    """
    _require_id(attempt_id, "attempt_id")
    _require_id(episode_uuid, "episode_uuid")
    rows = await _rows(
        graphiti,
        "MATCH (a:FractalChatWriteAttempt {attempt_id:$id, state:'OPEN'}) "
        "WHERE a.episode_uuid IS NULL OR a.episode_uuid = $u "
        "SET a.episode_uuid=$u RETURN a.attempt_id AS id",
        id=attempt_id, u=episode_uuid,
    )
    return len(rows) == 1 and _attests(rows[0].get("id"), attempt_id)


async def settle_chat_write_attempt(graphiti, attempt_id: str, settlement: str = "completed") -> bool:
    """Settle an OPEN attempt with a known settlement word; True if settled.

    An arbitrary settlement string would poison the durable record that
    later decides whether a group may resume, so only the vocabulary the
    pipeline itself uses is accepted.
    """
    _require_id(attempt_id, "attempt_id")
    if type(settlement) is not str or settlement not in _SETTLEMENTS:
        raise ValueError(f"settlement must be one of {sorted(_SETTLEMENTS)}")
    rows = await _rows(
        graphiti,
        "MATCH (a:FractalChatWriteAttempt {attempt_id:$id, state:'OPEN'}) "
        "SET a.state='SETTLED', a.settled_at=datetime(), a.settlement=$s "
        "RETURN a.attempt_id AS id",
        id=attempt_id, s=settlement,
    )
    return len(rows) == 1 and _attests(rows[0].get("id"), attempt_id)


# --- keeping erasure events open ----------------------------------------------------------------

async def reopen_for_unsettled_writes(graphiti) -> list[str]:
    """Reopen (RESOLVED included) and hold every erasure that an unsettled write crossed.

    Idempotent, one statement under the erasure control lock; called right after a write ends
    unconfirmed and again by the recovery sweep after a restart."""
    rows = await _rows(graphiti, LOCK_ERASURE_CONTROL + f"""
        MATCH (t:FractalErasure)
        OPTIONAL MATCH (c:FractalIngestClaim) WHERE {UNSETTLED_INGEST}
          AND {ingest_crosses_erasure()}
        WITH t, collect(DISTINCT c.group_id) AS g1
        OPTIONAL MATCH (a:FractalChatWriteAttempt) WHERE {UNSETTLED_CHAT} AND coalesce(a.erasure_revision,0) < t.revision
        WITH t, g1, collect(DISTINCT a.group_id) AS g2
        WITH t, g1 + g2 AS gs WHERE size(gs) > 0
        UNWIND gs AS g
        WITH t, collect(DISTINCT g) AS held
        SET t.blocked_groups = [x IN coalesce(t.blocked_groups,[]) WHERE NOT x IN held] + held,
            t.status = CASE WHEN t.status = 'PENDING_SCOPE' THEN 'PENDING_SCOPE' ELSE 'SCOPED' END,
            t.resolved_at = null, t.held_for_unsettled_write = true
        RETURN collect(t.event_id) AS events""")
    # collect() always yields exactly one row; zero/several rows or a
    # non-list events cell is malformed output, not "no erasure held".
    if len(rows) != 1:
        raise ValueError("malformed reopen result")
    return _event_ids(rows[0].get("events"))


_CONTAIN_BATCH = 1000


async def _contain_batches(graphiti, cypher: str, key_field: str, process):
    """Run one containment query in batches until it is exhausted.

    A single LIMIT batch starves every honest row behind a full batch of
    dirty/failing rows: they stay unsettled, so the next sweep returns the
    same first batch again and the rows behind it are never contained.
    Excluding every raw string key already seen this sweep (valid or not)
    lets the sweep walk past them; the examined cap keeps one sweep
    bounded, and a batch with no new string key makes no progress, so it
    stops instead of spinning on non-string keys exclusion cannot skip.
    """
    contained = 0
    truncated = False
    seen: set[str] = set()
    examined = 0
    while examined < _MAX_ROWS:
        rows = await _rows(graphiti, cypher, seen=sorted(seen))
        truncated = truncated or rows.truncated
        examined += len(rows)
        new_keys = 0
        for row in rows:
            raw_key = row.get(key_field)
            if type(raw_key) is str and raw_key not in seen:
                seen.add(raw_key)
                new_keys += 1
                if await process(row):
                    contained += 1
            # A duplicate row is one containment, not two; a non-string key
            # cannot be validated or excluded, so it is never processed.
        if len(rows) < _CONTAIN_BATCH:
            break
        if new_keys == 0:
            truncated = True  # full batch, no progress: rows remain
            break
    else:
        truncated = True  # examined cap hit on a full batch
    return contained, truncated


async def contain_known_unsettled_writes(graphiti) -> dict:
    """Recovery after a restart: attempts whose episode UUID was recorded are contained and settled."""
    from core.erasure_scope import mark_late_write

    async def contain_claim(c) -> bool:
        # Per-row isolation: one dirty/failing row must not strand every
        # later containment; an uncounted row stays unsettled and the next
        # sweep retries it (marking is idempotent), so nothing is falsely
        # contained.
        try:
            _require_id(c.get("k"), "claim_key"); _require_id(c.get("g"), "group_id")
            _require_id(c.get("u"), "episode_uuid")
            _require_revision(c.get("r"))
            await mark_late_write(graphiti, c["g"], c["r"], [c["u"]], ingest_claim_key=c["k"])
            # Counted only if the settlement actually landed on this claim:
            # an update matching nothing leaves the claim unsettled for the
            # next sweep, and reporting it contained would be a false proof.
            updated = await _rows(graphiti,
                "MATCH (c:FractalIngestClaim {claim_key:$k}) "
                "SET c.late_settled_at=datetime(), c.late_settlement='contained' "
                "RETURN c.claim_key AS k",
                k=c["k"])
            if len(updated) != 1 or not _attests(updated[0].get("k"), c["k"]):
                raise RuntimeError("ingest claim settlement did not land")
            return True
        except BaseException as exc:  # noqa: BLE001
            if _genuine_cancellation(exc):
                raise
            _safe_log("error", 
                "Could not contain an unsettled ingest claim (%s); it stays unsettled", safe_type_name(exc))
            return False

    async def contain_chat(a) -> bool:
        try:
            _require_id(a.get("id"), "attempt_id"); _require_id(a.get("g"), "group_id")
            _require_id(a.get("u"), "episode_uuid")
            _require_revision(a.get("r"))
            await mark_late_write(graphiti, a["g"], a["r"], [a["u"]], any_group=True)
            if not await settle_chat_write_attempt(graphiti, a["id"], "contained"):
                raise RuntimeError("chat attempt was not OPEN at settlement")
            return True
        except BaseException as exc:  # noqa: BLE001
            if _genuine_cancellation(exc):
                raise
            _safe_log("error", 
                "Could not contain an unsettled chat attempt (%s); it stays unsettled", safe_type_name(exc))
            return False

    contained, truncated_claims = await _contain_batches(graphiti, f"""
        MATCH (c:FractalIngestClaim) WHERE {UNSETTLED_INGEST} AND c.episode_uuid IS NOT NULL
          AND c.recall_receipt_id IS NULL
          AND NOT c.claim_key IN $seen
          AND EXISTS {{ MATCH (t:FractalErasure) WHERE {ingest_crosses_erasure()} }}
        RETURN c.claim_key AS k, c.group_id AS g, coalesce(c.erasure_revision,0) AS r, c.episode_uuid AS u LIMIT {_CONTAIN_BATCH}""",
        "k", contain_claim)
    contained_chat, truncated_chat = await _contain_batches(graphiti, f"""
        MATCH (a:FractalChatWriteAttempt) WHERE {UNSETTLED_CHAT} AND a.episode_uuid IS NOT NULL
          AND NOT a.attempt_id IN $seen
          AND EXISTS {{ MATCH (t:FractalErasure) WHERE t.revision > coalesce(a.erasure_revision,0) }}
        RETURN a.attempt_id AS id, a.group_id AS g, coalesce(a.erasure_revision,0) AS r, a.episode_uuid AS u LIMIT {_CONTAIN_BATCH}""",
        "id", contain_chat)
    result = _ContainResult(contained=contained + contained_chat)
    result.truncated = truncated_claims or truncated_chat
    if result.truncated:
        # Honest signal, not silent completeness: rows past the cap
        # stay unsettled and the next sweep must run again.
        _safe_log("warning", 
            "contain_known_unsettled_writes truncated at %d examined rows "
            "per section; unsettled rows remain for the next sweep",
            _MAX_ROWS)
    return result


# --- explicit settlement ------------------------------------------------------------------------

async def _list_batches(graphiti, cypher: str) -> list[dict]:
    """Walk one diagnostics query in batches until it is exhausted.

    A single LIMIT batch silently hid every blocker behind the first
    batch: settlement diagnostics looked complete while rows never
    shown kept their group paused. Excluding every raw string key
    already seen walks past them (a duplicate key is one blocker, not
    two); the examined cap keeps one listing bounded, and a batch with
    no new string key makes no progress, so it stops instead of
    spinning on non-string keys exclusion cannot skip — validation
    below then refuses those rows loudly. A null key is included by
    the first batch (``null IN []`` is false) and refused there, so it
    is never silently filtered by a later exclusion.
    """
    out = _Rows()
    seen: set[str] = set()
    examined = 0
    while examined < _MAX_ROWS:
        rows = await _rows(graphiti, cypher, seen=sorted(seen))
        out.truncated = out.truncated or rows.truncated
        examined += len(rows)
        new_keys = 0
        for row in rows:
            raw_key = row.get("key")
            if type(raw_key) is str:
                if raw_key in seen:
                    continue
                seen.add(raw_key)
                new_keys += 1
            out.append(row)
        if len(rows) < _CONTAIN_BATCH:
            break
        if new_keys == 0:
            out.truncated = True  # full batch, no progress
            break
    else:
        out.truncated = True  # examined cap hit on a full batch
    return out


async def list_unsettled_writes(graphiti) -> list[dict]:
    """Read-only diagnostics: attempts that block a group, and the erasures that make them matter.

    Batched per section up to ``_MAX_ROWS`` examined rows; settle what is
    listed and list again if a section ever reaches that cap."""
    ingest = await _list_batches(graphiti, f"""
        MATCH (c:FractalIngestClaim) WHERE {UNSETTLED_INGEST}
          AND NOT c.claim_key IN $seen
        OPTIONAL MATCH (t:FractalErasure) WHERE {ingest_crosses_erasure()}
        WITH c, collect(t.event_id) AS events WHERE size(events) > 0 OR c.recall_receipt_id IS NOT NULL
        RETURN 'ingest' AS kind, c.claim_key AS key, c.group_id AS group_id, c.state AS state,
               c.episode_uuid AS episode_uuid, toString(c.write_attempted_at) AS attempted_at, events LIMIT {_CONTAIN_BATCH}""")
    chat = await _list_batches(graphiti, f"""
        MATCH (a:FractalChatWriteAttempt) WHERE {UNSETTLED_CHAT}
          AND NOT a.attempt_id IN $seen
        OPTIONAL MATCH (t:FractalErasure) WHERE t.revision > coalesce(a.erasure_revision,0)
        WITH a, collect(t.event_id) AS events WHERE size(events) > 0
        RETURN 'chat' AS kind, a.attempt_id AS key, a.group_id AS group_id, a.state AS state,
               a.episode_uuid AS episode_uuid, toString(a.started_at) AS attempted_at, events LIMIT {_CONTAIN_BATCH}""")
    truncated = ingest.truncated or chat.truncated
    if truncated:
        _safe_log("warning", 
            "list_unsettled_writes truncated at %d examined rows per "
            "section; settle what is listed and list again", _MAX_ROWS)
    # Diagnostics decide settlement, so a dirty row must not attest a
    # blocker under a twin/empty identity or hide one behind a malformed
    # events cell: validate every field, fail loudly on malformed output.
    out = _Rows()
    out.truncated = truncated
    for row in ingest + chat:
        kind = row.get("kind")
        if type(kind) is not str or kind not in ("ingest", "chat"):
            raise ValueError("malformed unsettled-write kind")
        _require_id(row.get("key"), "key")
        _require_id(row.get("group_id"), "group_id")
        state = row.get("state")
        if state is not None:
            _diagnostic_token(state, "state")
        episode_uuid = row.get("episode_uuid")
        if episode_uuid is not None:
            _require_id(episode_uuid, "episode_uuid")
        attempted_at = row.get("attempted_at")
        if attempted_at is not None:
            _diagnostic_token(attempted_at, "attempted_at")
        out.append({"kind": kind, "key": row["key"], "group_id": row["group_id"],
                    "state": state, "episode_uuid": episode_uuid,
                    "attempted_at": attempted_at,
                    "events": _event_ids(row.get("events"))})
    return out


async def finish_chat_attempts(graphiti, attempts: list[dict] | None, *, completed: bool) -> None:
    """End of a chat persist pipeline (success or not). Never raises.

    An attempt whose episode UUID is known is contained (a no-op unless an erasure is newer than
    the write's snapshot) and settled. An attempt whose reply was lost (no UUID) stays OPEN: its
    objects are unknown, so the erasures it crossed are reopened and the group stays paused."""
    if attempts is None:
        return
    # Type before truthiness: an EvilList with __bool__=False skipped
    # the whole finish path, reopen sweep included, leaving crossed
    # erasures honestly-closed-looking (2026-12-16 probe).
    if type(attempts) is not list and type(attempts) is not tuple:
        # A str/dict would iterate into garbage entries, and a list subclass
        # can lie about len/iteration (an endless __iter__ hangs the finish
        # path and the reopen sweep below never runs); the durable attempts
        # stay OPEN either way, but say so once, not per character.
        _safe_log("error", 
            "finish_chat_attempts got a non-list; durable attempts still pause their groups")
        attempts = ()
    elif len(attempts) == 0:
        return
    elif len(attempts) > 1000:
        _safe_log("error", 
            "finish_chat_attempts capped at 1000; excess durable attempts stay OPEN")
        attempts = attempts[:1000]
    from core.erasure_scope import mark_late_write
    # Per-attempt isolation: one malformed entry (or one failed containment)
    # must not strand the remaining attempts unsettled, and the reopen sweep
    # runs regardless — it is what keeps crossed erasures honestly open.
    # Validate first, group by attempt id: an exact repeat is one
    # containment, but a repeat carrying a different group/revision/
    # episode is a conflict (same rule as record_chat_attempt_episode),
    # not a duplicate to skip — skipping it settled the attempt on the
    # first spelling while the second episode was never marked as a
    # late write. A conflicting id marks every claimed episode and
    # stays OPEN (group paused, reopen sweep below, recovery sweep can
    # still contain the recorded episode); it never settles here.
    by_id: dict[str, list[tuple[str, int, str]]] = {}
    for a in attempts:
        try:
            if type(a) is not dict:
                raise ValueError("attempt entry is not a dict")
            if a.get("uuid") is not None:
                attempt_id = _require_id(a.get("id"), "attempt id")
                group = _require_id(a.get("group"), "attempt group")
                episode_uuid = _require_id(a.get("uuid"), "attempt uuid")
                revision = _require_revision(a.get("revision"), "attempt revision")
                claim = (group, revision, episode_uuid)
                claims = by_id.setdefault(attempt_id, [])
                if claim not in claims:
                    claims.append(claim)
        except BaseException as exc:  # noqa: BLE001
            if _genuine_cancellation(exc):
                raise
            _safe_log("error", 
                "Could not settle a chat write attempt; the durable attempt still pauses the group")
    for attempt_id, claims in by_id.items():
        conflict = len(claims) > 1
        for group, revision, episode_uuid in claims:
            try:
                await mark_late_write(graphiti, group, revision, [episode_uuid], any_group=True)
            except BaseException as exc:  # noqa: BLE001
                if _genuine_cancellation(exc):
                    raise
                conflict = True  # unmarked claim: never settle over it
                _safe_log("error", 
                    "Could not settle a chat write attempt; the durable attempt still pauses the group")
        if conflict:
            if len(claims) > 1:
                _safe_log("error", 
                    "Conflicting duplicate chat write attempt entries; "
                    "every claimed episode marked, attempt left OPEN")
            continue
        try:
            if not await settle_chat_write_attempt(
                    graphiti, attempt_id, "completed" if completed is True else "contained"):
                # Not OPEN at settlement: the durable attempt may still
                # pause the group, so this must not pass silently.
                raise RuntimeError("chat attempt was not OPEN at settlement")
        except BaseException as exc:  # noqa: BLE001
            if _genuine_cancellation(exc):
                raise
            _safe_log("error", 
                "Could not settle a chat write attempt; the durable attempt still pauses the group")
    try:
        await reopen_for_unsettled_writes(graphiti)
    except BaseException as exc:  # noqa: BLE001
        if _genuine_cancellation(exc):
            raise
        _safe_log("error", 
            "Could not reopen erasures for unsettled writes; the durable attempts still pause the group")
