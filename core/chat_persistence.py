"""Chat persistence primitives.

The database counter is authoritative for turn ordering. Summary source windows
are read back from persisted episodes, never reconstructed from RAM or synthetic
UUIDs.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import unicodedata
from itertools import islice
from time import monotonic
from typing import Any

from core.erasure_guard import (
    LOCK_ERASURE_CONTROL, ErasureFenceChanged, ensure_erasure_constraints, visible_node,
)
from core.text_utils import is_mixed_script_identifier

logger = logging.getLogger(__name__)

_SHA256 = re.compile(r"[0-9a-f]{64}")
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


def _plain(value: str) -> str:
    # A str subclass can override strip/__eq__ and forge an identity
    # (Lying("   ").strip() == "owner"); rebuild from stored characters.
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


def _require_id(value: Any, name: str) -> str:
    """Exact identity: bounded, no whitespace/format chars, no look-alikes.

    Lists/ints/empty strings used to reach Cypher parameters (or the log
    line) verbatim. So did twins of a real identity: " owner", "own er",
    "owner\\u2028", zero-width/bidi suffixes and mixed-script homoglyphs
    ("own\\u0435r") each minted a parallel counter/conversation that renders
    as the real one. Refuse them; never clean one into the twin it imitates.
    Returns the plain string; callers must use the return value.
    """
    if not isinstance(value, str):
        raise ValueError(f"invalid {name}")
    plain = _plain(value)
    if (not plain or len(plain) > 512
            or any(ch.isspace() for ch in plain)
            or any(unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp")
                   for ch in plain)
            or is_mixed_script_identifier(plain)):
        raise ValueError(f"invalid {name}")
    return plain


def _records(result: Any, maximum: int) -> list:
    """Bounded record list; more than ``maximum`` is corruption, not data."""
    try:
        rows = list(islice(iter(result.records), maximum + 1))
    except Exception:
        raise RuntimeError("graph query returned unreadable records") from None
    if len(rows) > maximum:
        raise RuntimeError("graph query returned too many records")
    return rows


def _field(record: Any, key: str) -> Any:
    # dict.get unbound: a dict subclass get() must not forge a field value.
    if isinstance(record, dict):
        return dict.get(record, key)
    return record.get(key)


def _require_count(value: Any, name: str, maximum: int | None = None) -> int:
    if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
        raise RuntimeError(f"invalid {name} returned")
    return value


def _require_hash(value: Any, name: str) -> str | None:
    # fullmatch: "$" also matches before a trailing newline, so
    # "a"*64 + "\n" used to certify as a hash.
    if value is None:
        return None
    if not isinstance(value, str) or not _SHA256.fullmatch(_plain(value)):
        raise ValueError(f"invalid {name}")
    return _plain(value)


async def ensure_counter_constraint(graphiti) -> None:
    await graphiti.driver.execute_query(
        """
        CREATE CONSTRAINT chat_turn_counter_unique IF NOT EXISTS
        FOR (c:ChatTurnCounter)
        REQUIRE (c.user_id, c.conversation_id) IS UNIQUE
        """
    )


async def allocate_turn_index(graphiti, user_id: str, conversation_id: str) -> int:
    """Atomically allocate a unique 1-based turn index or fail closed."""
    user_id = _require_id(user_id, "user_id")
    conversation_id = _require_id(conversation_id, "conversation_id")
    await ensure_counter_constraint(graphiti)
    result = await graphiti.driver.execute_query(
        """
        MERGE (c:ChatTurnCounter {user_id:$user_id, conversation_id:$conversation_id})
        ON CREATE SET c.value = 0
        SET c.value = c.value + 1
        RETURN c.value AS turn_index
        """,
        user_id=user_id,
        conversation_id=conversation_id,
    )
    rows = _records(result, 1)
    if not rows:
        raise RuntimeError("turn index allocation returned no record")
    # Duplicate counter nodes returning two rows: picking rows[0] silently
    # chose one counter and could reissue an already-used turn index.
    try:
        turn_index = _field(rows[0], "turn_index")
    except Exception:
        raise RuntimeError("turn index allocation returned unreadable record") from None
    # bool is an int subclass: True used to pass as turn 1.
    if type(turn_index) is not int or not 1 <= turn_index <= MAX_TURN_INDEX:
        raise RuntimeError("invalid turn index allocated")
    return turn_index


async def get_conversation_turn_count(graphiti, user_id: str, conversation_id: str) -> int:
    user_id = _require_id(user_id, "user_id")
    conversation_id = _require_id(conversation_id, "conversation_id")
    result = await graphiti.driver.execute_query(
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
    rows = _records(result, 1)
    if not rows:
        return 0
    try:
        count = _field(rows[0], "turn_count")
    except Exception:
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
        result = await graphiti.driver.execute_query(
            query,
            user_id=user_id,
            conversation_id=conversation_id,
            start_turn_index=start_turn_index,
            end_turn_index=end_turn_index,
            expected_revision=expected_revision,
        )
        # Drop malformed rows instead of certifying them as a summary source:
        # non-string uuid/content or bool turn_index can never be exact.
        # Out-of-range and duplicate turn_index rows (corrupt/duplicated
        # nodes) used to be returned verbatim on timeout, so an incomplete
        # window could look full-sized; keep the first row per in-range
        # index only, bounded by window_size, sorted by turn_index.
        by_index: dict[int, dict[str, Any]] = {}
        # Bounded scan per poll; a hostile row (get() raising, lying str
        # subclass, look-alike uuid, megabyte body) is dropped alone and
        # must not kill the poll or leak its message into the caller.
        try:
            scanned = islice(iter(result.records), MAX_WINDOW_ROWS_SCANNED)
        except Exception:
            scanned = iter(())
        for record in scanned:
            try:
                index = _field(record, "turn_index")
                raw_uuid = _field(record, "uuid")
                raw_content = _field(record, "content")
                if (type(index) is not int
                        or not start_turn_index <= index <= end_turn_index
                        or index in by_index
                        or not (raw_content is None
                                or isinstance(raw_content, str))
                        or (isinstance(raw_content, str)
                            and len(_plain(raw_content)) > MAX_TURN_CONTENT_CHARS)):
                    continue
                uuid = _require_id(raw_uuid, "turn uuid")
            except Exception:
                continue
            by_index[index] = {
                "uuid": uuid,
                "content": _plain(raw_content) if raw_content else "",
                "turn_index": index,
            }
            if len(by_index) == expected_count:
                break
        turns = [by_index[index] for index in sorted(by_index)]
        if len(turns) == expected_count and [turn["turn_index"] for turn in turns] == list(range(start_turn_index, end_turn_index + 1)) and len({turn["uuid"] for turn in turns}) == expected_count:
            return turns
        if monotonic() >= deadline:
            logger.warning(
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
    result = await graphiti.driver.execute_query(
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
    rows = _records(result, 1)
    if not rows:
        return 0
    try:
        updated = _field(rows[0], "updated")
    except Exception:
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


async def finalize_chat_episode(
    graphiti, *, episode_uuid: str, user_id: str, group_id: str,
    expected_state: tuple[int, bool], metadata: dict,
) -> None:
    """Atomically admit exact raw chat episode and metadata at its original fence.

    The upstream add_episode transaction is separate. A denied finalization
    cannot certify a raw write. Summary sources are checked and marked in the
    same transaction; no content lookup or inferred author identity is used.
    """
    if not isinstance(metadata, dict):
        raise ValueError("invalid chat metadata contract")
    # Rebuild from stored items: a dict subclass get() forged
    # episode_kind="chat_turn" over a stored "evil", and the original
    # object was sent verbatim (e += $metadata), certifying the forgery.
    # The sanitised copy also closes mutation during the await below:
    # what was validated is exactly what is written.
    metadata = {_plain(k) if isinstance(k, str) else k: v
                for k, v in dict.items(metadata)}
    kind = metadata.get("episode_kind")
    if isinstance(kind, str):
        kind = _plain(kind)
        metadata["episode_kind"] = kind
    if kind not in _CHAT_FIELDS or set(metadata) != _CHAT_FIELDS[kind]:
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
        if (len(set(sources)) != 10 or type(derived) is not list
                or len(derived) != 10
                or [_require_id(d, "source uuid") for d in derived] != sources):
            raise ValueError("summary requires ten exact distinct source UUIDs")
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
        for flag in ("is_correction", "summarized", "recall_derived"):
            if type(metadata[flag]) is not bool:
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
        if len(set(source_ids)) != len(source_ids):
            raise ValueError("invalid recall_source_ids")
        metadata["recall_source_ids"] = source_ids
    else:
        # Bound the digit count before int(): a 5000-digit covers_turns
        # crashed on Python's int-conversion limit instead of a clean
        # contract refusal, and no real turn index needs 19 digits.
        # fullmatch: "$" let "11-20\n" certify as a covers range.
        covers = (_COVERS.fullmatch(_plain(metadata["covers_turns"]))
                  if isinstance(metadata["covers_turns"], str)
                  and len(_plain(metadata["covers_turns"])) <= 39 else None)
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
    result = await graphiti.driver.execute_query(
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
    except Exception:
        admitted = None
    if not isinstance(admitted, str) or _plain(admitted) != episode_uuid:
        raise ErasureFenceChanged("chat finalization not admitted at original erasure state")
