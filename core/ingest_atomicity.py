"""App-level ingest claims and exact-UUID finalization.

This layer does not pretend to make Graphiti's internal write transaction part of
our transaction. It closes Fractal-side concurrent duplicate races and makes
post-Graphiti fingerprint/group/authorship/origin finalization atomic.
"""

from __future__ import annotations

import unicodedata
import uuid
from datetime import datetime, timedelta, timezone

from neo4j.exceptions import ConstraintError

from core.erasure_guard import (
    ErasureFenceChanged, LOCK_ERASURE_CONTROL, OPEN_TOMBSTONE,
    UNSETTLED_INGEST, ensure_erasure_constraints, recall_group_hold,
)
from core.read_receipts import MAX_SOURCES as _MAX_RECEIPT_SOURCES
from core.read_receipts import SOURCES_STILL_HOLD, VerifiedReceipt
from core.text_utils import is_mixed_script_identifier


VALID_ORIGIN_CLASSES = {"owner", "agent_derived", "untrusted", "system"}

# Trust is monotonic: reclassification may only keep or lower it, never
# upgrade an untrusted/agent-derived episode into owner/system evidence.
_ORIGIN_RANK = {"untrusted": 0, "agent_derived": 1, "system": 2, "owner": 3}
_ORIGIN_RANK_CYPHER = (
    "CASE e.origin_class WHEN 'owner' THEN 3 WHEN 'system' THEN 2 "
    "WHEN 'agent_derived' THEN 1 WHEN 'untrusted' THEN 0 ELSE -1 END"
)
_MAX_ID_CHARS = 512


def _has_forbidden_chars(value: str) -> bool:
    # Cc/Cf/Cs/Zl/Zp: newline log forging, bidi/zero-width look-alike
    # identities and lone surrogates must never mint a distinct
    # claim/user/episode id (Zl/Zp render as line breaks in logs).
    return any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for ch in value)


async def ensure_ingest_claim_constraint(graphiti) -> None:
    await graphiti.driver.execute_query(
        """
        CREATE CONSTRAINT fractal_ingest_claim_unique IF NOT EXISTS
        FOR (c:FractalIngestClaim)
        REQUIRE c.claim_key IS UNIQUE
        """
    )


def _clean_part(value, field: str) -> str:
    # ":" is the key separator: allowing it inside a part makes
    # ("a:b", "c") and ("a", "b:c") the same claim, so one namespace
    # could block or release another namespace's ingest.
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    if len(value) > _MAX_ID_CHARS:
        raise ValueError(f"{field} exceeds {_MAX_ID_CHARS} characters")
    if ":" in value or any(ch.isspace() for ch in value) or _has_forbidden_chars(value):
        raise ValueError(f"{field} must not contain ':' or whitespace")
    if is_mixed_script_identifier(value):
        # Cyrillic look-alike inside a Latin group/fingerprint mints a
        # parallel claim namespace that renders as the real one.
        raise ValueError(f"{field} must not mix Cyrillic and Latin letters")
    return value


def claim_key(group_id: str, fingerprint: str) -> str:
    return f"{_clean_part(group_id, 'group_id')}:{_clean_part(fingerprint, 'fingerprint')}"


def _clean_id(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    cleaned = value.strip()
    if (len(cleaned) > _MAX_ID_CHARS or _has_forbidden_chars(cleaned)
            or any(ch.isspace() for ch in cleaned)
            or is_mixed_script_identifier(cleaned)):
        # Internal whitespace / Zl/Zp / homoglyph variants of a user id
        # MERGE a parallel User node in finalize; padding strip is the
        # one documented cleaning (cleaned token is what reaches driver).
        raise ValueError(f"{field} must be a clean id of at most {_MAX_ID_CHARS} characters")
    return cleaned


def _clean_token(value) -> str:
    return _clean_id(value, "token")


def _receipt_params(read_receipt) -> tuple[list, str | None, int | None, list]:
    """Validated (checks, receipt_id, revision, source_ids) for Cypher.

    A duck-typed or hand-built receipt must not smuggle an unbounded
    source list, a forged receipt id or lineage ids that were never in
    the verified checks into the atomic statement: the legit shape is
    verify_read_receipt's — distinct source ids, at most MAX_SOURCES,
    checks covering exactly those ids.
    """
    if read_receipt is None:
        return [], None, None, []
    if not isinstance(read_receipt, VerifiedReceipt):
        raise ValueError("read_receipt must be a VerifiedReceipt")
    receipt_id = read_receipt.receipt_id
    if not isinstance(receipt_id, str) or receipt_id != receipt_id.strip():
        raise ValueError("invalid read_receipt receipt_id")
    _clean_id(receipt_id, "receipt_id")
    revision = read_receipt.revision
    if type(revision) is not int or not 0 <= revision <= 10**12:
        raise ValueError("invalid read_receipt revision")
    source_ids = read_receipt.source_ids
    if (not isinstance(source_ids, (tuple, list)) or not source_ids
            or len(source_ids) > _MAX_RECEIPT_SOURCES
            or len(set(source_ids)) != len(source_ids)):
        raise ValueError("invalid read_receipt source_ids")
    for source_id in source_ids:
        if not isinstance(source_id, str) or source_id != source_id.strip():
            raise ValueError("invalid read_receipt source_id")
        _clean_id(source_id, "source_id")
    checks = read_receipt.checks()
    if not isinstance(checks, list) or len(checks) != len(source_ids):
        raise ValueError("read_receipt checks do not cover its source_ids")
    seen = set()
    for check in checks:
        if not isinstance(check, dict) or set(check) != {"uuid", "type", "group_id", "text"}:
            raise ValueError("invalid read_receipt check")
        if check["type"] not in {"Episodic", "Entity"} or not isinstance(check["text"], str):
            raise ValueError("invalid read_receipt check")
        _clean_id(check["uuid"], "source_id")
        _clean_part(check["group_id"], "group_id")
        seen.add(check["uuid"])
    if seen != set(source_ids):
        raise ValueError("read_receipt checks do not cover its source_ids")
    return checks, receipt_id, revision, list(source_ids)


async def acquire_ingest_claim(
    graphiti,
    *,
    group_id: str,
    fingerprint: str,
    ttl_seconds: int = 300,
    expected_revision: int | None = None,
) -> str | None:
    """Acquire one unique claim or return None when another claim owns identity."""
    if expected_revision is not None and (
            type(expected_revision) is not int or not 0 <= expected_revision <= 10**12):
        raise ValueError("invalid expected erasure revision")
    if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or not 30 <= ttl_seconds <= 7 * 24 * 3600:
        raise ValueError("ttl_seconds must be an int between 30 seconds and 7 days")
    key = claim_key(group_id, fingerprint)
    await ensure_ingest_claim_constraint(graphiti)
    await ensure_erasure_constraints(graphiti)
    token = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    expires = now + timedelta(seconds=ttl_seconds)

    # A timestamp alone is never proof that Graphiti did not write: the upstream
    # transaction is not fenced by our token. The only proof of "never reached
    # Graphiti" is the durable write-attempt marker, which the owner commits
    # (compare-and-set on its token) *before* it calls add_episode. A claim past
    # its TTL with no marker and no episode UUID can therefore be replaced; any
    # other existing claim stays until reconciliation.
    for _ in range(2):
        try:
            # Admitted only if no erasure *in this group* happened since the caller observed
            # revision `expected_revision`; erasures in other groups do not affect this write.
            result = await graphiti.driver.execute_query(
                LOCK_ERASURE_CONTROL + """
                WHERE $expected_revision IS NULL OR NOT EXISTS {
                    MATCH (t:FractalErasure {group_id:$group_id}) WHERE t.revision > $expected_revision }
                CREATE (c:FractalIngestClaim {
                    claim_key:$claim_key,
                    group_id:$group_id,
                    fingerprint:$fingerprint,
                    token:$token,
                    state:'PENDING',
                    attempt_protocol:1,
                    erasure_revision:coalesce(gate.revision,0),
                    created_at:datetime($now),
                    expires_at:datetime($expires)
                })
                RETURN c.token AS token
                """,
                claim_key=key,
                group_id=group_id,
                fingerprint=fingerprint,
                token=token,
                now=now.isoformat(),
                expires=expires.isoformat(),
                expected_revision=expected_revision,
            )
            if not result.records:
                raise ErasureFenceChanged("ingest claim not admitted: an erasure in this group happened meanwhile")
            if result.records[0].get("token") != token:
                # str(None)=='None' once attested a claim the writer does
                # not hold; only the exact token we minted is proof.
                raise RuntimeError("ingest claim token mismatch: claim not attested")
            return token
        except ConstraintError:
            # Only a uniqueness conflict is evidence of an existing claim.
            # Database outages, auth errors, and query failures must propagate.
            if not await _discard_unattempted_expired_claim(graphiti, key, now):
                return None
    return None


async def _discard_unattempted_expired_claim(graphiti, key: str, now: datetime) -> bool:
    """Delete an expired claim only if no write attempt was ever recorded.

    The SET takes the node's write lock first, so the conditions below are read
    after any concurrent write-attempt marker has committed.
    """
    result = await graphiti.driver.execute_query(
        """
        MATCH (c:FractalIngestClaim {claim_key:$claim_key})
        SET c.lock_serial = coalesce(c.lock_serial, 0) + 1
        WITH c
        WHERE c.state = 'PENDING'
          AND c.attempt_protocol = 1
          AND c.episode_uuid IS NULL
          AND c.write_attempted_at IS NULL
          AND c.expires_at < datetime($now)
        DELETE c
        RETURN 1 AS discarded
        """,
        claim_key=key,
        now=now.isoformat(),
    )
    return bool(result.records)


class ReadReceiptStale(RuntimeError):
    """A source of a derived write was deleted or changed before its episode could be finalized."""

    def __init__(self, code: str):
        super().__init__(f"read receipt no longer holds at finalization: {code}")
        self.code = code


class IngestClaimLost(RuntimeError):
    """The claim is no longer this writer's; Graphiti must not be called."""


async def mark_ingest_claim_write_attempt(
    graphiti, *, group_id: str, fingerprint: str, token: str,
    read_receipt=None, user_id: str | None = None,
) -> int:
    """Durably record, before add_episode, that this owner is about to call Graphiti.

    Compare-and-set on token + PENDING. Raises IngestClaimLost if the claim was
    discarded or replaced, in which case the caller must not write. Returns the
    number of attempts recorded (rate-limit retries call Graphiti again).
    """
    token = _clean_token(token)
    if user_id is not None:
        user_id = _clean_id(user_id, "user_id")
    checks, receipt_id, receipt_revision, _source_ids = _receipt_params(read_receipt)
    result = await graphiti.driver.execute_query(
        LOCK_ERASURE_CONTROL + """
        MATCH (c:FractalIngestClaim {claim_key:$claim_key})
        SET c.lock_serial = coalesce(c.lock_serial, 0) + 1
        WITH c
        WHERE c.token = $token AND c.state = 'PENDING'
          AND NOT """ + recall_group_hold("$group_id", source_claim=True) + """
          AND NOT EXISTS { MATCH (t:FractalErasure) WHERE """ + OPEN_TOMBSTONE + """
                            AND $group_id IN coalesce(t.blocked_groups,[t.group_id]) }
          AND ($source_receipt_id IS NULL OR (
            NOT EXISTS { MATCH (other:FractalIngestClaim {group_id:$group_id})
                         WHERE other.token <> $token AND """
                         + UNSETTLED_INGEST.replace("c.", "other.") + """ }
            AND NOT EXISTS { MATCH (:FractalChatWriteAttempt {group_id:$group_id, state:'OPEN'}) }))
          AND (""" + SOURCES_STILL_HOLD + """)
        SET c.write_attempts = coalesce(c.write_attempts, 0) + 1,
            c.write_attempted_at = coalesce(c.write_attempted_at, datetime()),
            c.recall_receipt_id = $source_receipt_id,
            c.recall_receipt_revision = $receipt_revision,
            c.recall_scope_version = CASE WHEN $source_receipt_id IS NULL THEN null ELSE 1 END,
            c.recall_source_ids = CASE WHEN $source_receipt_id IS NULL THEN null ELSE [s IN $source_checks | s.uuid] END,
            c.recall_source_groups = CASE WHEN $source_receipt_id IS NULL THEN null ELSE [s IN $source_checks | s.group_id] END,
            c.recall_source_types = CASE WHEN $source_receipt_id IS NULL THEN null ELSE [s IN $source_checks | s.type] END
        RETURN c.write_attempts AS attempts
        """,
        claim_key=claim_key(group_id, fingerprint),
        token=token, group_id=group_id,
        source_checks=checks,
        source_receipt_id=receipt_id,
        receipt_revision=receipt_revision,
        source_receipt_user=user_id, source_claim_token=token,
    )
    if not result.records:
        raise IngestClaimLost("ingest claim is no longer held by this writer; not calling Graphiti")
    attempts = result.records[0].get("attempts")
    if type(attempts) is not int or not 1 <= attempts <= 1_000_000:
        # int(True)==1 / int('3')==3 once attested a forged attempt count.
        raise RuntimeError("ingest claim attempt count not attested")
    return attempts


async def release_ingest_claim(
    graphiti,
    *,
    group_id: str,
    fingerprint: str,
    token: str,
    confirmed_no_write: bool = False,
) -> bool:
    """Release this writer's own claim; True only if a claim was actually deleted.

    The caller asserts it never reached Graphiti; the database re-checks that
    independently: the claim must carry this token, still be PENDING, have no
    episode UUID and no recorded write attempt. A claim of another writer (a
    different token) or one with possible upstream effects is never touched.
    """
    token = _clean_token(token)
    if confirmed_no_write is not True:
        raise PermissionError("claim release requires confirmed no-write evidence")
    result = await graphiti.driver.execute_query(
        """
        MATCH (c:FractalIngestClaim {claim_key:$claim_key})
        SET c.lock_serial = coalesce(c.lock_serial, 0) + 1
        WITH c
        WHERE c.token = $token AND c.state = 'PENDING'
          AND c.episode_uuid IS NULL AND c.write_attempted_at IS NULL
        DELETE c
        RETURN 1 AS released
        """,
        claim_key=claim_key(group_id, fingerprint),
        token=token,
    )
    return bool(result.records)


async def mark_ingest_claim_episode_created(
    graphiti,
    *,
    group_id: str,
    fingerprint: str,
    token: str,
    episode_uuid: str,
) -> None:
    token = _clean_token(token)
    episode_uuid = _clean_id(episode_uuid, "episode_uuid")
    result = await graphiti.driver.execute_query(
        """
        MATCH (c:FractalIngestClaim {claim_key:$claim_key, token:$token, state:'PENDING'})
        SET c.episode_uuid=$episode_uuid, c.episode_created_at=datetime()
        RETURN c.token AS token
        """,
        claim_key=claim_key(group_id, fingerprint),
        token=token,
        episode_uuid=episode_uuid,
    )
    if not result.records:
        raise RuntimeError("ingest claim disappeared after Graphiti episode creation")


async def mark_ingest_claim_failed(
    graphiti,
    *,
    group_id: str,
    fingerprint: str,
    token: str,
    error_type: str,
) -> bool:
    """Keep ambiguous claims durable; never overwrite an already committed claim.

    Returns True only if a PENDING claim was actually marked, so a lost
    or already-committed claim is visible to the caller, not silent.
    """
    token = _clean_token(token)
    if not isinstance(error_type, str):
        raise ValueError("error_type must be a string")
    # Slice before cleaning (one-for-one replacement): a 20M-char error
    # type once scanned for 2.6s to keep 120 chars. Zl/Zp are line
    # breaks in logs, so they are inerted like Cc/Cf/Cs.
    error_type = "".join(
        ch if unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Zl", "Zp"} else " "
        for ch in error_type[:120])
    result = await graphiti.driver.execute_query(
        """
        MATCH (c:FractalIngestClaim {claim_key:$claim_key, token:$token, state:'PENDING'})
        SET c.state='RECONCILIATION_REQUIRED',
            c.failed_at=datetime(), c.error_type=$error_type
        WITH c
        OPTIONAL MATCH (e:Episodic {uuid:c.episode_uuid})
        FOREACH (_ IN CASE WHEN e IS NULL THEN [] ELSE [1] END |
            SET e.erasure_quarantined=true)
        RETURN 1 AS marked
        """,
        claim_key=claim_key(group_id, fingerprint),
        token=token,
        error_type=error_type,
    )
    return bool(result.records)


async def read_ingest_claim(graphiti, *, group_id: str, fingerprint: str) -> dict:
    """Read a durable per-chunk receipt, including after a process restart.

    No replay, release, promotion or repair is authorized by this receipt.
    Absence of a claim is not proof that no upstream write happened.
    """
    result = await graphiti.driver.execute_query(
        """
        MATCH (c:FractalIngestClaim {claim_key:$claim_key})
        OPTIONAL MATCH (e:Episodic {uuid:c.episode_uuid})
        RETURN c.state AS state, c.episode_uuid AS episode_uuid,
               c.ingest_quality AS ingest_quality, c.content_sha256 AS content_sha256,
               c.error_type AS error_type,
               (e IS NOT NULL AND coalesce(e.deleted,false)=false
                AND coalesce(e.erasure_quarantined,false)=false
                AND NOT EXISTS { MATCH (:FractalErasure {target_uuid:e.uuid}) }) AS episode_live
        """,
        claim_key=claim_key(group_id, fingerprint),
    )
    if len(result.records) != 1:
        return {"status": "unknown", "writes_performed": False}
    raw = result.records[0]
    # Stored rows are untrusted input to this receipt: echo only inert,
    # bounded, known-shape values, never a newline uuid / 100k error
    # type verbatim, and never attest committed_* on a garbage digest.
    def _inert_id(value):
        try:
            cleaned = _clean_id(value, "id")
        except ValueError:
            return None
        return cleaned if cleaned == value else None

    sha = raw.get("content_sha256")
    if not (isinstance(sha, str) and len(sha) == 64
            and all(ch in "0123456789abcdef" for ch in sha)):
        sha = None
    error_type = raw.get("error_type")
    if isinstance(error_type, str):
        error_type = "".join(
            ch if unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Zl", "Zp"} else " "
            for ch in error_type[:120])
    else:
        error_type = None
    row = {
        "state": raw.get("state") if raw.get("state") in {
            "PENDING", "COMMITTED", "RECONCILIATION_REQUIRED"} else None,
        "episode_uuid": _inert_id(raw.get("episode_uuid")),
        "ingest_quality": raw.get("ingest_quality") if raw.get("ingest_quality") in {
            "complete", "degraded", "unknown"} else None,
        "content_sha256": sha,
        "error_type": error_type,
        "episode_live": raw.get("episode_live") is True,
    }
    if row["state"] == "COMMITTED" and row["episode_live"] and sha is not None:
        status = {"complete": "committed_complete", "degraded": "committed_degraded"}.get(
            row["ingest_quality"], "unconfirmed")
    else:
        status = "unconfirmed"
    return {**row, "status": status, "writes_performed": False}



async def classify_episode_origin(
    graphiti,
    *,
    episode_uuid: str,
    origin_class: str,
    authoritative_fact: bool = False,
) -> None:
    """Classify an exact existing episode and propagate non-owner Entity taint.

    This is for direct Graphiti write paths that cannot use the Fractal ingest
    claim workflow (for example persisted chat turns/summaries). Unknown origin
    is never inferred. Non-owner taint is monotonic and therefore fail-closed.
    """
    if not isinstance(origin_class, str) or origin_class not in VALID_ORIGIN_CLASSES:
        raise ValueError("invalid origin_class")
    episode_uuid = _clean_id(episode_uuid, "episode_uuid")
    if not isinstance(authoritative_fact, bool):
        raise ValueError("authoritative_fact must be a bool")

    result = await graphiti.driver.execute_query(
        """
        MATCH (e:Episodic {uuid:$episode_uuid})
        WHERE e.origin_class IS NULL
           OR ($origin_rank <= """ + _ORIGIN_RANK_CYPHER + """
               AND NOT (coalesce(e.authoritative_fact,false) = false
                        AND $authoritative_fact = true))
        SET e.authoritative_fact=CASE
                WHEN $origin_rank < """ + _ORIGIN_RANK_CYPHER + """
                THEN $authoritative_fact
                ELSE coalesce(e.authoritative_fact,false) OR $authoritative_fact END
        SET e.origin_class=$origin_class
        WITH e
        OPTIONAL MATCH (e)-[:MENTIONS]->(n:Entity)
        FOREACH (_ IN CASE
            WHEN n IS NULL OR $origin_class = 'owner' THEN []
            ELSE [1]
        END | SET n.has_non_owner_source=true)
        RETURN e.uuid AS uuid
        """,
        episode_uuid=episode_uuid,
        origin_class=origin_class,
        origin_rank=_ORIGIN_RANK[origin_class],
        authoritative_fact=authoritative_fact,
    )
    if not result.records:
        raise LookupError(
            "episode not found or origin reclassification would upgrade trust")


async def finalize_episode_identity(
    graphiti,
    *,
    episode_uuid: str,
    group_id: str,
    fingerprint: str,
    claim_token: str,
    user_id: str | None,
    origin_class: str,
    ingest_quality: str = "unknown",
    content_sha256: str | None = None,
    read_receipt=None,
) -> None:
    """Atomically finalize identity, quality, origin, taint and account association.

    With ``read_receipt`` (a verified core.read_receipts.VerifiedReceipt) the same statement re-verifies that every
    source the write is derived from still exists once, is visible and has the verified text, and records the
    lineage (``recall_source_ids``, ``recall_derived``, ``recall_receipt_id``) on the episode. If a source was
    deleted or changed since the check, nothing is finalized (ReadReceiptStale) and the caller contains the episode.

    ``has_non_owner_source`` is a monotonic taint on Entity nodes. A derived or
    untrusted episode can therefore never silently become trusted merely because
    Graphiti merges its extracted entity with an owner-derived entity later.
    """
    if not isinstance(origin_class, str) or origin_class not in VALID_ORIGIN_CLASSES:
        raise ValueError("invalid origin_class")
    episode_uuid = _clean_id(episode_uuid, "episode_uuid")
    claim_token = _clean_id(claim_token, "claim_token")
    if user_id is not None:
        user_id = _clean_id(user_id, "user_id")
    if not isinstance(ingest_quality, str) or ingest_quality not in {"complete", "degraded", "unknown"}:
        raise ValueError("invalid ingest quality")
    if content_sha256 is not None and (
        not isinstance(content_sha256, str) or len(content_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in content_sha256)
    ):
        # A garbage digest must not be persisted even at unknown quality:
        # later readers would treat the stored value as a real digest.
        raise ValueError("content_sha256 must be a lowercase sha256 hex digest")
    if ingest_quality != "unknown" and content_sha256 is None:
        raise ValueError("exact content digest required for known ingest quality")
    checks, receipt_id, _receipt_revision, source_ids = _receipt_params(read_receipt)

    result = await graphiti.driver.execute_query(
        LOCK_ERASURE_CONTROL + """
        MATCH (e:Episodic {uuid:$episode_uuid})
        MATCH (c:FractalIngestClaim {claim_key:$claim_key, token:$claim_token, state:'PENDING'})
        WHERE c.episode_uuid=$episode_uuid
          AND NOT EXISTS { MATCH (t:FractalErasure {group_id:$group_id}) WHERE t.revision > c.erasure_revision }
          AND coalesce(e.erasure_quarantined,false)=false
          AND NOT EXISTS { MATCH (:FractalErasure {target_uuid:e.uuid}) }
          AND coalesce(e.deleted,false)=false
          AND (e.origin_class IS NULL OR $origin_rank <= """ + _ORIGIN_RANK_CYPHER + """)
          AND (($recall_receipt_id IS NULL AND c.recall_receipt_id IS NULL)
               OR c.recall_receipt_id=$recall_receipt_id)
          AND (""" + SOURCES_STILL_HOLD + """)
        SET e.fingerprint=$fingerprint,
            e.group_id=$group_id,
            e.origin_class=$origin_class,
            e.ingest_quality=$ingest_quality,
            e.content_sha256=$content_sha256,
            e.ingest_event_id=$claim_token,
            e.source_identity_status='unknown',
            e.ingest_erasure_revision=c.erasure_revision,
            c.ingest_quality=$ingest_quality,
            c.content_sha256=$content_sha256,
            c.state='COMMITTED',
            c.committed_at=datetime()
        FOREACH (_ IN CASE WHEN size($recall_source_ids) > 0 THEN [1] ELSE [] END |
            SET e.recall_source_ids = $recall_source_ids, e.recall_derived = true, e.recall_receipt_id = $recall_receipt_id
        )
        FOREACH (_ IN CASE WHEN $user_id IS NULL THEN [] ELSE [1] END |
            MERGE (u:User {user_id:$user_id})
            MERGE (e)-[:STORED_FOR]->(u)
        )
        FOREACH (_ IN CASE WHEN $user_id IS NOT NULL AND $origin_class='owner' THEN [1] ELSE [] END |
            MERGE (u:User {user_id:$user_id})
            MERGE (u)-[:AUTHORED]->(e)
        )
        WITH e
        OPTIONAL MATCH (e)-[:MENTIONS]->(n:Entity)
        FOREACH (_ IN CASE
            WHEN n IS NULL OR $origin_class = 'owner' THEN []
            ELSE [1]
        END | SET n.has_non_owner_source=true)
        RETURN e.uuid AS uuid
        """,
        episode_uuid=episode_uuid,
        claim_key=claim_key(group_id, fingerprint),
        claim_token=claim_token,
        fingerprint=fingerprint,
        group_id=group_id,
        user_id=user_id,
        origin_class=origin_class,
        origin_rank=_ORIGIN_RANK[origin_class],
        ingest_quality=ingest_quality,
        content_sha256=content_sha256,
        source_checks=checks,
        source_receipt_id=receipt_id,
        source_receipt_user=user_id, source_claim_token=claim_token,
        recall_source_ids=source_ids,
        recall_receipt_id=receipt_id,
    )
    if not result.records:
        if read_receipt is not None:
            from core.read_receipts import ReadReceiptRejected
            from core.read_receipts import verify_read_receipt
            try:
                await verify_read_receipt(graphiti, user_id=user_id, receipt_id=receipt_id,
                                          source_ids=source_ids,
                                          _source_claim_token=claim_token)
            except ReadReceiptRejected as exc:
                raise ReadReceiptStale(exc.code) from exc
        raise RuntimeError("episode finalization not admitted: missing target, claim, or an erasure in this group happened meanwhile")
