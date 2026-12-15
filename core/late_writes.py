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

import unicodedata
from itertools import islice
from uuid import uuid4

from core.erasure_guard import (
    LOCK_ERASURE_CONTROL, UNSETTLED_CHAT, UNSETTLED_INGEST, ErasureFenceChanged,
    ensure_erasure_constraints, ingest_crosses_erasure, recall_group_hold,
)


_MAX_ROWS = 10_000


async def _rows(graphiti, cypher: str, **params) -> list[dict]:
    # Bounded consumption: a broken/endless records iterable must not hang
    # the erasure fence in a sync loop no outer timeout can interrupt.
    records = (await graphiti.driver.execute_query(cypher, **params)).records
    return [dict(r) for r in islice(records, _MAX_ROWS)]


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
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 512
        or value != value.strip()
        or any(ch.isspace() or unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
               for ch in value)
    ):
        raise ValueError(f"{field} must be an exact non-empty identifier")
    return value


# --- chat attempts ----------------------------------------------------------------------------

async def begin_chat_write_attempt(graphiti, *, group_id: str, expected_revision: int, persist_id: str,
                                   body_sha256: str | None = None) -> str:
    """Record, before add_episode, that this chat write is about to reach Graphiti.

    Admitted only at the revision the caller observed (the chat path is fenced globally); the
    record carries that revision, which is what makes an erasure that comes later "newer"."""
    _require_id(group_id, "group_id")
    _require_id(persist_id, "persist_id")
    if isinstance(expected_revision, bool) or not isinstance(expected_revision, int) or not 0 <= expected_revision <= 10**12:
        raise ValueError("expected_revision must be a non-negative int")
    if body_sha256 is not None and not (
        isinstance(body_sha256, str)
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
    if len(rows) != 1:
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
    return len(rows) == 1


async def settle_chat_write_attempt(graphiti, attempt_id: str, settlement: str = "completed") -> bool:
    """Settle an OPEN attempt with a known settlement word; True if settled.

    An arbitrary settlement string would poison the durable record that
    later decides whether a group may resume, so only the vocabulary the
    pipeline itself uses is accepted.
    """
    _require_id(attempt_id, "attempt_id")
    if not isinstance(settlement, str) or settlement not in _SETTLEMENTS:
        raise ValueError(f"settlement must be one of {sorted(_SETTLEMENTS)}")
    rows = await _rows(
        graphiti,
        "MATCH (a:FractalChatWriteAttempt {attempt_id:$id, state:'OPEN'}) "
        "SET a.state='SETTLED', a.settled_at=datetime(), a.settlement=$s "
        "RETURN a.attempt_id AS id",
        id=attempt_id, s=settlement,
    )
    return len(rows) == 1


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
    events = rows[0].get("events") if rows else []
    return [e for e in events if isinstance(e, str)] if isinstance(events, list) else []


async def contain_known_unsettled_writes(graphiti) -> dict:
    """Recovery after a restart: attempts whose episode UUID was recorded are contained and settled."""
    from core.erasure_scope import mark_late_write
    contained = 0
    claims = await _rows(graphiti, f"""
        MATCH (c:FractalIngestClaim) WHERE {UNSETTLED_INGEST} AND c.episode_uuid IS NOT NULL
          AND c.recall_receipt_id IS NULL
          AND EXISTS {{ MATCH (t:FractalErasure) WHERE {ingest_crosses_erasure()} }}
        RETURN c.claim_key AS k, c.group_id AS g, coalesce(c.erasure_revision,0) AS r, c.episode_uuid AS u LIMIT 1000""")
    # Per-row isolation: one dirty/failing row must not strand every later
    # containment; an uncounted row stays unsettled and the next sweep
    # retries it (marking is idempotent), so nothing is falsely contained.
    import logging
    for c in claims:
        try:
            _require_id(c.get("k"), "claim_key"); _require_id(c.get("g"), "group_id")
            _require_id(c.get("u"), "episode_uuid")
            if isinstance(c.get("r"), bool) or not isinstance(c.get("r"), int) or not 0 <= c["r"] <= 10**12:
                raise ValueError("erasure_revision must be a bounded non-negative int")
            await mark_late_write(graphiti, c["g"], c["r"], [c["u"]], ingest_claim_key=c["k"])
            await graphiti.driver.execute_query(
                "MATCH (c:FractalIngestClaim {claim_key:$k}) SET c.late_settled_at=datetime(), c.late_settlement='contained'",
                k=c["k"])
            contained += 1
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).error(
                "Could not contain an unsettled ingest claim (%s); it stays unsettled", type(exc).__name__)
    chats = await _rows(graphiti, f"""
        MATCH (a:FractalChatWriteAttempt) WHERE {UNSETTLED_CHAT} AND a.episode_uuid IS NOT NULL
          AND EXISTS {{ MATCH (t:FractalErasure) WHERE t.revision > coalesce(a.erasure_revision,0) }}
        RETURN a.attempt_id AS id, a.group_id AS g, coalesce(a.erasure_revision,0) AS r, a.episode_uuid AS u LIMIT 1000""")
    for a in chats:
        try:
            _require_id(a.get("id"), "attempt_id"); _require_id(a.get("g"), "group_id")
            _require_id(a.get("u"), "episode_uuid")
            if isinstance(a.get("r"), bool) or not isinstance(a.get("r"), int) or not 0 <= a["r"] <= 10**12:
                raise ValueError("erasure_revision must be a bounded non-negative int")
            await mark_late_write(graphiti, a["g"], a["r"], [a["u"]], any_group=True)
            if not await settle_chat_write_attempt(graphiti, a["id"], "contained"):
                raise RuntimeError("chat attempt was not OPEN at settlement")
            contained += 1
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).error(
                "Could not contain an unsettled chat attempt (%s); it stays unsettled", type(exc).__name__)
    return {"contained": contained}


# --- explicit settlement ------------------------------------------------------------------------

async def list_unsettled_writes(graphiti) -> list[dict]:
    """Read-only diagnostics: attempts that block a group, and the erasures that make them matter."""
    ingest = await _rows(graphiti, f"""
        MATCH (c:FractalIngestClaim) WHERE {UNSETTLED_INGEST}
        OPTIONAL MATCH (t:FractalErasure) WHERE {ingest_crosses_erasure()}
        WITH c, collect(t.event_id) AS events WHERE size(events) > 0 OR c.recall_receipt_id IS NOT NULL
        RETURN 'ingest' AS kind, c.claim_key AS key, c.group_id AS group_id, c.state AS state,
               c.episode_uuid AS episode_uuid, toString(c.write_attempted_at) AS attempted_at, events LIMIT 1000""")
    chat = await _rows(graphiti, f"""
        MATCH (a:FractalChatWriteAttempt) WHERE {UNSETTLED_CHAT}
        OPTIONAL MATCH (t:FractalErasure) WHERE t.revision > coalesce(a.erasure_revision,0)
        WITH a, collect(t.event_id) AS events WHERE size(events) > 0
        RETURN 'chat' AS kind, a.attempt_id AS key, a.group_id AS group_id, a.state AS state,
               a.episode_uuid AS episode_uuid, toString(a.started_at) AS attempted_at, events LIMIT 1000""")
    return ingest + chat


async def finish_chat_attempts(graphiti, attempts: list[dict] | None, *, completed: bool) -> None:
    """End of a chat persist pipeline (success or not). Never raises.

    An attempt whose episode UUID is known is contained (a no-op unless an erasure is newer than
    the write's snapshot) and settled. An attempt whose reply was lost (no UUID) stays OPEN: its
    objects are unknown, so the erasures it crossed are reopened and the group stays paused."""
    import logging
    if not attempts:
        return
    if not isinstance(attempts, (list, tuple)):
        # A str/dict would iterate into garbage entries; the durable
        # attempts stay OPEN either way, but say so once, not per character.
        logging.getLogger(__name__).error(
            "finish_chat_attempts got a non-list; durable attempts still pause their groups")
        attempts = ()
    elif len(attempts) > 1000:
        logging.getLogger(__name__).error(
            "finish_chat_attempts capped at 1000; excess durable attempts stay OPEN")
        attempts = attempts[:1000]
    from core.erasure_scope import mark_late_write
    # Per-attempt isolation: one malformed entry (or one failed containment)
    # must not strand the remaining attempts unsettled, and the reopen sweep
    # runs regardless — it is what keeps crossed erasures honestly open.
    for a in attempts:
        try:
            if not isinstance(a, dict):
                raise ValueError("attempt entry is not a dict")
            if a.get("uuid"):
                _require_id(a.get("id"), "attempt id")
                _require_id(a.get("group"), "attempt group")
                _require_id(a.get("uuid"), "attempt uuid")
                revision = a.get("revision")
                if isinstance(revision, bool) or not isinstance(revision, int) or not 0 <= revision <= 10**12:
                    raise ValueError("attempt revision must be a non-negative int")
                await mark_late_write(graphiti, a["group"], revision, [a["uuid"]], any_group=True)
                await settle_chat_write_attempt(graphiti, a["id"], "completed" if completed is True else "contained")
        except Exception:  # noqa: BLE001
            logging.getLogger(__name__).error(
                "Could not settle a chat write attempt; the durable attempt still pauses the group")
    try:
        await reopen_for_unsettled_writes(graphiti)
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).error(
            "Could not reopen erasures for unsettled writes; the durable attempts still pause the group")
