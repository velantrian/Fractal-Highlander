from __future__ import annotations

import asyncio
import itertools
import logging
import hashlib
import math
import re
import unicodedata
from datetime import datetime, timezone
from time import perf_counter

import openai
from graphiti_core.llm_client.errors import RateLimitError as GraphitiRateLimitError

from core.config import get_config
from core.cancellation import cancel_requests
from core.driver_bounds import bounded_await
from core.erasure_guard import (
    GroupWriteRestricted, live_previous_episode_uuids, read_erasure_state, require_erasure_revision,
    require_group_writable,
)
from core.embeddings import get_embedding
from core.graphiti_client import get_write_semaphore
from core.ingest_atomicity import (
    VALID_ORIGIN_CLASSES,
    _clean_id as _atomic_clean_id,
    acquire_ingest_claim,
    claim_key,
    finalize_episode_identity,
    mark_ingest_claim_episode_created,
    mark_ingest_claim_failed,
    mark_ingest_claim_write_attempt,
    release_ingest_claim,
    ReadReceiptStale,
)
from core.read_receipts import MAX_SOURCES as _MAX_RECEIPT_SOURCES
from core.read_receipts import merge_lineage_into_existing, verify_read_receipt
from core.text_utils import fingerprint, is_mixed_script_identifier, split_into_semantic_chunks, MC_VIRAMA_GLYPHS, safe_type_name

logger = logging.getLogger(__name__)


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, 9/9 sites) escaped
    # verbatim with its message -- breaking the "never raises"
    # settlement/containment contract, aborting a failed chunk before
    # erasure containment and unconfirmed-write counting, and losing
    # the result of an ingest whose chunks were already written and
    # finalized. Same guard as core.memory_ops/api.jobs. The logger
    # call itself is sync with no await point, so no genuine
    # cancellation is swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001
        pass


def _real_isinstance(value, types) -> bool:
    # isinstance() consults a hostile __class__ property, which can
    # raise BaseException+secret verbatim (2026-12-17 probe, 42/53
    # holes through every raw site in this module) or spoof a type
    # it does not store -- a fake str reached the driver as episode
    # content and a fake source_description routed as "personal".
    # Classify by real type only; honest subclasses still count
    # where the caller then reads through the base class.
    return issubclass(type(value), types)


MEMORY_TYPES = {"personal", "project", "knowledge", "experience"}

# Heuristic bounds: a vector is an embedding (<= a few thousand dims), a
# document above the upload cap must not become tens of thousands of
# add_episode calls, and driver records are never trusted to be finite
# just because the Cypher says LIMIT 2.
_MAX_VECTOR_DIM = 8192
_MAX_TEXT_CHARS = 16_000_000
_MAX_TURN_INDEX = 10**12

# Every driver query in this module goes through _execute: the raw
# execute_query sites were unbounded (2026-12-16 probe) -- a hanging
# driver hung episode_exists forever, a driver-raised TimeoutError
# leaked its bolt URI with credentials and masqueraded as budget
# expiry, and a self-cancelling driver masqueraded as the caller
# being cancelled. 180s matches the other driver boundaries.
_DRIVER_TIMEOUT_S = 180.0
# Settlement/containment on the cancel and error paths is shielded so
# it can finish while the caller is cancelled, but shield alone is
# unbounded: a hanging settlement hung the cancellation itself. The
# shielded work keeps running in the background past this budget; its
# late result is discarded, never attested, and the durable claim
# (pending TTL / reconciliation / recovery sweep) reconciles.
_SETTLEMENT_TIMEOUT_S = 30.0


async def _execute(graphiti, query: str, **params):
    """One bounded driver query; failure attests nothing, leaks nothing."""
    try:
        return await bounded_await(
            graphiti.driver.execute_query(query, **params),
            _DRIVER_TIMEOUT_S)
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        raise RuntimeError("ingest driver query timed out") from None
    except Exception:
        raise RuntimeError("ingest driver query failed") from None


def _consume_settlement(task: "asyncio.Task") -> None:
    try:
        if not asyncio.Task.cancelled(task):
            asyncio.Task.exception(task)
    except BaseException:
        pass


async def _bounded_settlement(coro, *, what: str):
    """Shielded settlement/containment with an honest bound.

    Returns the settlement result, or None when it did not finish in
    budget or failed: the caller then keeps its original outcome
    (cancellation propagates, the chunk stays unconfirmed) instead of
    hanging or being masked by a settlement error. A second, real
    cancellation of the caller still propagates at once; the inner
    work cancelling itself does not masquerade as that.
    """
    task = asyncio.ensure_future(coro)
    current = asyncio.current_task()
    cancelling_before = cancel_requests(current) if current is not None else 0
    try:
        return await bounded_await(asyncio.shield(task), _SETTLEMENT_TIMEOUT_S)
    except asyncio.CancelledError:
        task.add_done_callback(_consume_settlement)
        if current is not None and cancel_requests(current) > cancelling_before:
            raise
        _safe_log("error", "Ingest %s cancelled itself; outcome unconfirmed", what)
        return None
    except Exception:  # noqa: BLE001 - settlement must not mask the original outcome
        task.add_done_callback(_consume_settlement)
        _safe_log("error", "Ingest %s did not settle in budget; outcome unconfirmed", what)
        return None


# Glyphs that render blank but are not whitespace/format characters:
# braille blank, Hangul fillers, object replacement, inherent vowels and
# the combining grapheme joiner. "personal" + U+2800 used to mint a
# parallel partition that renders exactly as "personal".
_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so category-C
# refusal missed them; explicit here, not via mixed-script heuristic.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc viramas / musical stems render as nothing alone: a free label
# «chat»+U+A9C0 (exempt from the mixed-script check) twinned «chat».
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils

# A live episode only: deleted, erasure-quarantined or erasure-targeted
# episodes must not be mutated, moved between groups, linked or resolved
# as if they were current memory.
_LIVE_EPISODE = (
    "coalesce(e.deleted, false) = false "
    "AND coalesce(e.erasure_quarantined, false) = false "
    "AND NOT EXISTS { MATCH (:FractalErasure {target_uuid: e.uuid}) }"
)


def _clean_label(value, field: str, *, max_len: int = 512) -> str:
    """One clean single-line identifier/label, or ValueError.

    Dirty ids (list/int/whitespace/newline/bidi) used to reach Cypher params
    verbatim: a list user_id even derived origin_class='owner' from its
    truthiness. Reject before any query, never coerce. Exact ``str`` only:
    a subclass with a lying ``strip()`` swapped one identity for another.
    Invisible/blank glyphs, private-use/noncharacter code points and
    NFD/fullwidth spellings are look-alike twins of a real label, so the
    twin partition would be written while the real one stayed untouched.
    """
    if type(value) is not str:
        raise ValueError(f"invalid {field}")
    cleaned = value.strip()
    if (not cleaned or len(cleaned) > max_len
            or any(ch in _BLANK_GLYPHS or ch in _FORMAT_MN or ch in _MC_VIRAMAS
                   or unicodedata.category(ch) in ("Cc", "Cf", "Co", "Cn", "Cs", "Me", "Zl", "Zp")
                   or (ch != " " and unicodedata.category(ch) == "Zs")
                   or "\ufe00" <= ch <= "\ufe0f"
                   or "\U000e0100" <= ch <= "\U000e01ef"
                   for ch in cleaned)
            or not any(unicodedata.category(ch)[0] in "LN"
                       or unicodedata.category(ch) == "So"
                       for ch in cleaned)
            or unicodedata.normalize("NFKC", cleaned) != cleaned):
        raise ValueError(f"invalid {field}")
    # Identifiers must not mix Cyrillic and Latin letters: search already
    # refused a mixed group_id, but ingest minted it, splitting one
    # partition into a reachable and an unreachable look-alike twin.
    # Free labels (source_description, person_name) may be bilingual.
    if field not in ("source_description", "person_name") and is_mixed_script_identifier(cleaned):
        raise ValueError(f"invalid {field}")
    return cleaned


def _clean_optional_label(value, field: str, *, max_len: int = 512) -> str | None:
    # isinstance first: `value == ""` ran arbitrary __eq__ -- a truthy-eq
    # object silently became "absent" (dirty identity downgraded, not
    # refused) and a raising __eq__ escaped raw.
    if value is None or (type(value) is str and value == ""):
        return None
    return _clean_label(value, field, max_len=max_len)


def _validate_vector(vector, field: str = "vector") -> list[float]:
    if type(vector) not in (list, tuple):
        raise ValueError(f"invalid {field}")
    if len(vector) > _MAX_VECTOR_DIM:
        raise ValueError(f"invalid {field}")
    out = []
    for item in vector:
        if type(item) not in (int, float):
            raise ValueError(f"invalid {field}")
        try:
            value = float(item)  # a huge int raised raw OverflowError here
        except OverflowError:
            raise ValueError(f"invalid {field}") from None
        if not math.isfinite(value):
            raise ValueError(f"invalid {field}")
        out.append(value)
    return out


def _bounded_records(result, limit: int = 3) -> list:
    """At most ``limit`` driver records, whatever the driver hands back.

    LIMIT 2 in Cypher is not a bound on a broken/hostile result object:
    iterating an endless records iterable hung the caller in a sync loop
    no timeout could interrupt, and len()/truthiness on a generator
    crashed or attested a write that matched nothing.
    """
    try:
        records = getattr(result, "records", None)
    except BaseException:  # noqa: BLE001 - hostile records property
        return []
    if records is None:
        return []
    try:
        return list(itertools.islice(iter(records), limit))
    except BaseException:  # noqa: BLE001 - hostile/broken iterator
        # Sync read with no await point: a records iterable raising
        # KeyboardInterrupt/SystemExit+secret attests nothing, and
        # [] is the fail-closed direction for every caller here
        # (not confirmed / no duplicate / not found).
        return []


async def _resolve_episode_uuid(
    graphiti,
    *,
    episode_uuid: str | None = None,
    content: str | None = None,
    group_id: str | None = None,
) -> str:
    """Resolve one episode exactly or fail closed on ambiguity."""
    clean_uuid = _clean_optional_label(episode_uuid, "episode_uuid")
    if clean_uuid:
        return clean_uuid
    if content is not None and type(content) is not str:
        raise ValueError("invalid content")
    if not content:
        raise ValueError("episode_uuid or content is required")
    group_id = _clean_optional_label(group_id, "group_id")

    query = f"""
    MATCH (e:Episodic)
    WHERE e.content = $content
      AND ($group_id IS NULL OR e.group_id = $group_id)
      AND {_LIVE_EPISODE}
    RETURN e.uuid AS uuid
    LIMIT 2
    """
    result = await _execute(graphiti,
        query,
        content=content,
        group_id=group_id,
    )
    uuids = []
    for record in _bounded_records(result):
        try:
            uuids.append(_clean_label(record["uuid"], "episode_uuid"))
        except (ValueError, KeyError, TypeError):
            raise RuntimeError("episode lookup returned a malformed uuid") from None
    if not uuids:
        raise LookupError("episode not found")
    if len(uuids) != 1:
        raise RuntimeError(
            "episode content lookup is ambiguous; supply episode_uuid instead of mutating by content"
        )
    return str(uuids[0])


class AmbiguousGraphitiWrite(RuntimeError):
    """An add_episode attempt may have stored the chunk; never repeat it automatically."""


class UnconfirmedEpisodeIdentity(RuntimeError):
    """Matching episode exists but its ingest identity is not confirmed."""


async def episode_exists(
    graphiti, fp: str, content: str, group_id: str | None = None, *,
    origin_class: str | None = None, user_id: str | None = None,
    source_description: str | None = None,
) -> bool:
    """Confirm exact content, committed claim, origin and requested authorship.

    Legacy, orphaned and normalization-colliding records require reconciliation,
    not an automatic rewrite or a success receipt.
    """
    fp = _clean_label(fp, "fingerprint")
    if type(content) is not str or not content:
        raise ValueError("invalid content")
    group_id = _clean_optional_label(group_id, "group_id")
    user_id = _clean_optional_label(user_id, "user_id")
    source_description = _clean_optional_label(source_description, "source_description")
    if origin_class is not None and (type(origin_class) is not str or origin_class not in VALID_ORIGIN_CLASSES):
        raise ValueError("invalid origin_class")
    result = await _execute(graphiti,
        """
        MATCH (e:Episodic)
        WHERE coalesce(e.deleted, false) = false
          AND coalesce(e.erasure_quarantined,false)=false
          AND NOT EXISTS { MATCH (:FractalErasure {target_uuid:e.uuid}) }
          AND ($group_id IS NULL OR e.group_id = $group_id)
          AND (e.fingerprint = $fp OR e.content = $content)
        OPTIONAL MATCH (c:FractalIngestClaim)
        WHERE c.group_id = e.group_id AND c.fingerprint = e.fingerprint
          AND c.episode_uuid = e.uuid AND c.state = 'COMMITTED'
          AND c.ingest_quality = 'complete'
          AND c.content_sha256 = $content_sha256
          AND c.token = e.ingest_event_id
        WITH e, count(c) AS committed
        RETURN e.uuid AS uuid,
               coalesce(committed = 1 AND e.content = $content AND e.fingerprint = $fp
                AND e.ingest_quality = 'complete'
                AND e.content_sha256 = $content_sha256
                AND ($source_description IS NULL OR e.source_description = $source_description)
                AND e.origin_class IN ['owner','agent_derived','untrusted','system']
                AND ($origin_class IS NULL OR e.origin_class = $origin_class)
                AND ($user_id IS NULL OR EXISTS {
                    MATCH (e)-[:STORED_FOR]->(:User {user_id:$user_id})
                })
                AND (e.origin_class <> 'owner' OR $user_id IS NULL OR EXISTS {
                    MATCH (:User {user_id:$user_id})-[:AUTHORED]->(e)
                }), false) AS confirmed
        ORDER BY confirmed DESC
        LIMIT 2
        """,
        fp=fp, content=content, group_id=group_id,
        origin_class=origin_class, user_id=user_id, source_description=source_description,
        content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
    )
    records = _bounded_records(result)
    if not records:
        return False
    # Any competing matching record is an ambiguity, not confirmation.
    # Live neo4j Record is not a dict; read the field by key, fail closed.
    confirmed = None
    if len(records) == 1:
        try:
            confirmed = records[0]["confirmed"]
        except BaseException:  # noqa: BLE001 - hostile record getitem
            confirmed = None
    if confirmed is True:
        return True
    raise UnconfirmedEpisodeIdentity("matching episode identity unconfirmed; reconciliation required")


async def find_similar_episode(
    graphiti,
    vector: list[float],
    threshold: float = 0.95,
    group_id: str | None = None,
) -> str | None:
    """Return one semantically similar episode UUID inside the requested namespace."""
    vector = _validate_vector(vector)
    if not vector:
        return None
    # Exact int/float only (bool excluded by type): a float subclass
    # with a lying __float__ reached the driver, and math.isfinite
    # on a huge int raised raw OverflowError -- bound first.
    if (type(threshold) not in (int, float)
            or not -1.0 <= threshold <= 1.0
            or not math.isfinite(threshold)):
        raise ValueError("invalid threshold")
    group_id = _clean_optional_label(group_id, "group_id")
    try:
        result = await _execute(graphiti,
            """
            CALL db.index.vector.queryNodes('fractal_episodic_vector', 5, $vector)
            YIELD node, score
            WHERE score >= $threshold
              AND coalesce(node.deleted, false) = false
              AND coalesce(node.erasure_quarantined, false) = false
              AND NOT EXISTS { MATCH (:FractalErasure {target_uuid: node.uuid}) }
              AND ($group_id IS NULL OR node.group_id = $group_id)
            RETURN node.uuid AS uuid, score
            ORDER BY score DESC
            LIMIT 1
            """,
            vector=vector,
            threshold=threshold,
            group_id=group_id,
        )
    except Exception as exc:  # index may be absent in minimal deployments
        _safe_log("debug", "Vector duplicate lookup unavailable: %s", safe_type_name(exc))
        return None
    records = _bounded_records(result, 1)
    if not records:
        return None
    try:
        return _clean_label(records[0]["uuid"], "episode_uuid")
    except BaseException:  # noqa: BLE001 - hostile record getitem
        return None  # a malformed stored uuid confirms no duplicate


async def update_last_seen(graphiti, uuid: str, group_id: str) -> None:
    """Touch one live episode in its own group; never move it.

    This used to SET e.group_id=$group_id, so a "last seen" touch could
    silently move an episode across the personal/project partition.
    """
    uuid = _clean_label(uuid, "episode_uuid")
    group_id = _clean_label(group_id, "group_id")
    result = await _execute(graphiti,
        f"""
        MATCH (e:Episodic {{uuid:$uuid}})
        WHERE e.group_id = $group_id AND {_LIVE_EPISODE}
        SET e.last_seen_at=$timestamp
        RETURN e.uuid AS uuid
        """,
        uuid=uuid,
        timestamp=datetime.now(timezone.utc).isoformat(),
        group_id=group_id,
    )
    if not _bounded_records(result, 1):
        raise LookupError("live episode not found in group for last-seen update")


async def set_fingerprint(
    graphiti,
    fp: str,
    content: str | None = None,
    *,
    episode_uuid: str | None = None,
    group_id: str | None = None,
) -> None:
    fp = _clean_label(fp, "fingerprint")
    uuid = await _resolve_episode_uuid(
        graphiti,
        episode_uuid=episode_uuid,
        content=content,
        group_id=group_id,
    )
    result = await _execute(graphiti,
        f"MATCH (e:Episodic {{uuid:$uuid}}) "
        f"WHERE ($group_id IS NULL OR e.group_id = $group_id) AND {_LIVE_EPISODE} "
        "SET e.fingerprint=$fingerprint RETURN e.uuid AS uuid",
        uuid=uuid,
        fingerprint=fp,
        group_id=_clean_optional_label(group_id, "group_id"),
    )
    if not _bounded_records(result, 1):
        raise LookupError("live episode not found for fingerprint update")


async def set_embedding(
    graphiti,
    content: str | None,
    vector: list[float],
    *,
    episode_uuid: str | None = None,
    group_id: str | None = None,
) -> None:
    vector = _validate_vector(vector, "embedding")
    if not vector:
        raise ValueError("refusing to persist an empty embedding")
    uuid = await _resolve_episode_uuid(
        graphiti,
        episode_uuid=episode_uuid,
        content=content,
        group_id=group_id,
    )
    result = await _execute(graphiti,
        f"MATCH (e:Episodic {{uuid:$uuid}}) "
        f"WHERE ($group_id IS NULL OR e.group_id = $group_id) AND {_LIVE_EPISODE} "
        "SET e.embedding=$vector RETURN e.uuid AS uuid",
        uuid=uuid,
        vector=vector,
        group_id=_clean_optional_label(group_id, "group_id"),
    )
    if not _bounded_records(result, 1):
        raise LookupError("live episode not found for embedding update")


async def set_group_id(
    graphiti,
    content: str | None,
    group_id: str,
    *,
    episode_uuid: str | None = None,
) -> None:
    group_id = _clean_label(group_id, "group_id")
    uuid = await _resolve_episode_uuid(
        graphiti,
        episode_uuid=episode_uuid,
        content=content,
        group_id=None,
    )
    result = await _execute(graphiti,
        f"MATCH (e:Episodic {{uuid:$uuid}}) WHERE {_LIVE_EPISODE} "
        "SET e.group_id=$group_id RETURN e.uuid AS uuid",
        uuid=uuid,
        group_id=group_id,
    )
    if not _bounded_records(result, 1):
        raise LookupError("live episode not found for group update")


async def link_user(
    graphiti,
    fp: str,
    user_id: str,
    *,
    group_id: str | None = None,
) -> None:
    fp = _clean_label(fp, "fingerprint")
    user_id = _clean_label(user_id, "user_id")
    group_id = _clean_optional_label(group_id, "group_id")
    result = await _execute(graphiti,
        f"""
        MATCH (e:Episodic {{fingerprint:$fingerprint}})
        WHERE ($group_id IS NULL OR e.group_id=$group_id)
          AND {_LIVE_EPISODE}
        RETURN e.uuid AS uuid
        LIMIT 2
        """,
        fingerprint=fp,
        group_id=group_id,
    )
    uuids = []
    for record in _bounded_records(result):
        try:
            uuids.append(_clean_label(record["uuid"], "episode_uuid"))
        except (ValueError, KeyError, TypeError):
            raise RuntimeError("fingerprint lookup returned a malformed uuid") from None
    if len(uuids) != 1:
        raise RuntimeError("fingerprint does not resolve to exactly one episode")

    from core.authorship import attach_author

    await attach_author(uuids[0], user_id)


# Combining marks that only respell a routing word («perso\u0301nal»,
# «удали\u0300»): dropped in routing copies, never in stored text.
_ROUTE_COMBINING = {cp: None for cp in range(0x0300, 0x0370)}


def _route_key(value: str) -> str:
    """Skeleton-folded routing copy: same central registry as identity.

    A respelled source («persоnal» with Cyrillic о, «persona1»,
    «pérsonal») used to miss every routing token and file personal
    material into the knowledge group (2026-12-17 probe, 12 holes).
    Lowercase first so the lower skeleton applies uniformly; accent
    fold is the adaptive router's table (й/ё untouched). Stored text
    and source_description stay verbatim.
    """
    from core.access_gate import _identity_key
    from core.adaptive_answer import _ACCENT_FOLD

    return _identity_key(
        value.lower().translate(_ACCENT_FOLD).translate(_ROUTE_COMBINING))


def _infer_memory_type(text: str, source_description: str = "") -> str:
    """Heuristic routing only; an explicit memory_type always wins."""
    if type(text) is not str:
        raise TypeError("text must be a string")
    if source_description is None:
        source_description = ""
    if type(source_description) is not str:
        raise TypeError("source_description must be a string")
    text_lower = text.lower()
    # Token/stem routing: «личность» (personality) is not «личное» (personal),
    # and "unpersonal" is not personal either. The source is folded whole
    # (combining marks dropped before tokenising, so «perso\u0301nal» is
    # one token) and stems are folded the same way, so a twin spelling
    # routes like the honest word.
    tokens = re.findall(r"[^\W_]+", _route_key(source_description),
                        flags=re.UNICODE)
    if any(t == _route_key("personal")
           or (t.startswith(_route_key("личн"))
               and not t.startswith(_route_key("личност")))
           for t in tokens):
        return "personal"
    if any(t == _route_key("project") or t.startswith(_route_key("проект"))
           for t in tokens):
        return "project"
    if any(t == _route_key("experience") or t.startswith(_route_key("опыт"))
           for t in tokens):
        return "experience"

    personal_keywords = (
        "я ", "мне ", "мой ", "моя ", "мои ", "меня ", "семья", "привычки",
        "отношения", "эмоции",
    )
    project_keywords = (
        "проект", "задача", "разработка", "код", "архитектура", "репозиторий",
        "коммит", "деплой", "документация",
    )
    experience_keywords = (
        "ошибка", "проблема", "решение", "успех", "паттерн", "урок", "опыт",
        "результат", "итог",
    )

    # Honest keywords scan the whole text (fast C substring, old
    # semantics preserved exactly); twin spellings («мoя семья» with
    # Latin o) count via a folded head sample -- folding a multi-MB
    # text whole cost ~600 ms per 1M chars in dict translates.
    folded_head = _route_key(text[:16_384])
    scores = {
        "personal": sum(k in text_lower or _route_key(k) in folded_head
                        for k in personal_keywords),
        "project": sum(k in text_lower or _route_key(k) in folded_head
                       for k in project_keywords),
        "experience": sum(k in text_lower or _route_key(k) in folded_head
                          for k in experience_keywords),
    }
    best_type = max(scores, key=scores.get)
    return best_type if scores[best_type] > 0 else "knowledge"


def resolve_group_id(memory_type: str) -> str:
    if type(memory_type) is not str or memory_type.strip().lower() not in MEMORY_TYPES:
        raise ValueError("invalid memory_type")
    memory_type = memory_type.strip().lower()
    config = get_config()
    return {
        "personal": config.memory.personal_group_id,
        "project": config.memory.project_group_id,
        "knowledge": config.memory.knowledge_group_id,
        "experience": config.memory.experience_group_id,
    }[memory_type]


def _get_group_id(memory_type: str) -> str:
    """Backward-compatible alias for resolve_group_id."""
    return resolve_group_id(memory_type)


async def remember_text(
    graphiti,
    text: str,
    *,
    source_description: str = "user_chat",
    user_id: str | None = None,
    memory_type: str | None = None,
) -> dict:
    if type(text) is not str:
        raise TypeError("text must be a string")
    source_description = _clean_label(source_description, "source_description")
    user_id = _clean_optional_label(user_id, "user_id")
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("text is empty")
    # An explicit memory_type is validated, never silently replaced by the
    # heuristic: ""/False/123 used to route as if the caller said nothing.
    routed_type = memory_type if memory_type is not None else _infer_memory_type(
        cleaned, source_description)
    return await ingest_text_document(
        graphiti,
        cleaned,
        source_description=source_description,
        user_id=user_id,
        group_id=resolve_group_id(routed_type),
    )


async def _settle_unfinished_claim(graphiti, *, group_id: str, fingerprint: str, token: str,
                                   write_started: bool, error_type: str) -> str:
    """Decide what a claim becomes when its chunk did not finish. Never raises.

    "released": no attempt reached Graphiti (this process never called it and the
        database holds no write-attempt marker), so only this writer's claim is
        deleted, by token, and a retry of the same chunk can proceed.
    "reconciliation": Graphiti may have written (an attempt was made, even one that
        raised a rate limit or timeout); the claim is kept as RECONCILIATION_REQUIRED.
    "pending": settlement itself failed (database unreachable). This writer never
        called Graphiti; the claim stays PENDING and, having no marker, can be
        replaced once its TTL has passed.
    """
    try:
        if not write_started:
            if await release_ingest_claim(graphiti, group_id=group_id, fingerprint=fingerprint,
                                          token=token, confirmed_no_write=True):
                return "released"
            # Not deleted: a write-attempt marker exists (its commit may have been
            # acknowledged ambiguously) or the claim is no longer ours.
        await mark_ingest_claim_failed(graphiti, group_id=group_id, fingerprint=fingerprint,
                                       token=token, error_type=error_type)
        return "reconciliation"
    except Exception:  # noqa: BLE001 - settlement must not mask the original failure
        _safe_log("error", "Failed to settle unfinished ingest claim")
        return "reconciliation" if write_started else "pending"


async def _contain_if_erased_meanwhile(graphiti, group_id: str, since_revision: int | None,
                                       episode_uuids: list[str], *, claim_fingerprint: str | None = None) -> None:
    """An erasure in this group landed while add_episode was running: contain what it wrote.

    Known episode UUIDs: their derived objects are marked (and the claim settled). A chunk whose
    write reached Graphiti but whose episode is UNKNOWN (reply lost): nothing can be marked, so the
    erasures it crossed are reopened and held; the claim stays unsettled, which pauses the group
    until an explicit settlement (core.late_writes). Never raises (it runs inside error handling);
    if it fails, the durable claim itself still pauses the group (require_group_writable) and the
    recovery sweep repeats this after a restart.
    """
    if since_revision is None:
        return
    try:
        from core.erasure_scope import mark_late_write
        from core.late_writes import reopen_for_unsettled_writes
        if episode_uuids:
            result = await mark_late_write(
                graphiti, group_id, since_revision, episode_uuids,
                ingest_claim_key=claim_key(group_id, claim_fingerprint) if claim_fingerprint else None)
            if result.get("events") and claim_fingerprint:
                await _execute(graphiti,
                    "MATCH (c:FractalIngestClaim {claim_key:$k}) "
                    "WHERE c.late_settled_at IS NULL AND c.recall_receipt_id IS NULL "
                    "SET c.late_settled_at=datetime(), c.late_settlement='contained'",
                    k=claim_key(group_id, claim_fingerprint))
        if claim_fingerprint:
            # Even with a known UUID, an event's relation can still be UNKNOWN.
            # Only the durable claim may hold it until the scope is verified.
            await reopen_for_unsettled_writes(graphiti)
    except Exception:  # noqa: BLE001
        _safe_log("error", "Could not contain objects written during an erasure: group paused is not guaranteed")


async def _contain_stale_derivation(graphiti, episode_uuid: str) -> None:
    """Isolate an unfinalized episode; the common claim-based late-write path marks its graph."""
    try:
        from core.erasure_guard import quarantine_unconfirmed_episode
        await quarantine_unconfirmed_episode(graphiti, episode_uuid)
    except Exception:  # noqa: BLE001
        _safe_log("error", "Could not contain a derived episode whose source vanished")


async def ingest_text_document(
    graphiti,
    text: str,
    *,
    source_description: str = "uploaded_text",
    user_id: str | None = None,
    job_id: str | None = None,
    group_id: str | None = None,
    origin_class: str | None = None,
    expected_revision: int | None = None,
    read_receipt=None,
) -> dict:
    """Canonical Graphiti-native text ingestion path with durable origin.

    ``read_receipt`` (core.read_receipts.VerifiedReceipt): the write is a retelling of those delivered sources. It is
    verified again before every chunk reaches Graphiti and inside the atomic finalization of every stored chunk, which
    also records the lineage on the episode; a source deleted or changed meanwhile contains the already created episode
    and its derived objects instead of finalizing it.

    A unique Fractal ingest claim is acquired before Graphiti writes. This closes
    concurrent same-group/fingerprint races at the app boundary. Graphiti still
    owns its internal transaction; after it returns the exact episode UUID,
    fingerprint/group/origin/authorship are finalized atomically in one Cypher query.

    When a caller does not state origin explicitly, authenticated owner ingestion
    (``user_id`` present) is classified as ``owner``; anonymous/internal ingestion
    fails closed to ``untrusted``.
    """
    from api.jobs import update_upload_job
    from core.rate_limit_retry import with_rate_limit_retry
    from core.safe_graphiti import filter_graphiti_results

    # Validate every boundary value before any claim, job update or Graphiti
    # call: a list user_id must not derive origin 'owner' from truthiness,
    # and a dirty group/source must not be written into the graph verbatim.
    if type(text) is not str:
        raise TypeError("text must be a string")
    if len(text) > _MAX_TEXT_CHARS:
        raise ValueError("text too large")
    source_description = _clean_label(source_description, "source_description")
    user_id = _clean_optional_label(user_id, "user_id")
    job_id = _clean_optional_label(job_id, "job_id")
    group_id = _clean_optional_label(group_id, "group_id")
    # Same strict id finalize will apply, but BEFORE claim/add_episode:
    # "own er"/"a/b"/"a[b]" used to write the episode first and only
    # then fail finalize, leaving an orphan without origin/authorship.
    if user_id is not None:
        user_id = _atomic_clean_id(user_id, "user_id")
    if group_id is not None:
        group_id = _atomic_clean_id(group_id, "group_id")
    if origin_class is not None and (type(origin_class) is not str
                                     or origin_class not in VALID_ORIGIN_CLASSES):
        raise ValueError("invalid origin_class")
    if expected_revision is not None and (type(expected_revision) is not int
                                          or expected_revision < 0):
        raise ValueError("invalid expected_revision")
    receipt_id = None
    receipt_sources = None
    if read_receipt is not None:
        # Capture once: a hostile receipt property raised
        # BaseException+secret verbatim, and re-reading receipt_id /
        # source_ids at verify time let a property swap the sources
        # after validation. Exact list/tuple only: a list subclass
        # with a lying __len__/__iter__ leaked or forged lineage.
        try:
            raw_receipt_id = getattr(read_receipt, "receipt_id", None)
            raw_sources = getattr(read_receipt, "source_ids", None)
        except BaseException:  # noqa: BLE001
            raise ValueError("invalid read_receipt") from None
        receipt_id = _clean_label(raw_receipt_id, "receipt_id")
        if type(raw_sources) not in (list, tuple) \
                or len(raw_sources) > _MAX_RECEIPT_SOURCES:
            raise ValueError("invalid read_receipt source_ids")
        receipt_sources = [_clean_label(source_id, "read_receipt source_id")
                           for source_id in raw_sources]

    cleaned = text.strip()
    if not cleaned:
        raise ValueError("text is empty")
    if read_receipt is not None:
        # refused as a whole, before any chunk is claimed or sent: ReadReceiptRejected is not swallowed per chunk
        await verify_read_receipt(graphiti, user_id=user_id, receipt_id=receipt_id,
                                  source_ids=list(receipt_sources))
    if not group_id:
        group_id = _atomic_clean_id(
            get_config().memory.knowledge_group_id, "group_id")

    resolved_origin_class = origin_class or ("owner" if user_id else "untrusted")
    if resolved_origin_class not in VALID_ORIGIN_CLASSES:
        raise ValueError(f"invalid origin_class: {resolved_origin_class!r}")

    chunks = split_into_semantic_chunks(cleaned, max_chunk_size=1500, min_chunk_size=200)
    if not chunks:
        raise ValueError("text produced no ingestible chunks")

    # Capture once for the entire operation. Queued callers supply the revision
    # captured BEFORE scheduling, not a new revision when the task wakes up.
    if expected_revision is None:
        expected_revision, _ = await read_erasure_state(graphiti)
    else:
        await require_erasure_revision(graphiti, expected_revision, group_id=group_id)
    started = perf_counter()
    total_chunks = len(chunks)
    warnings: list[str] = []
    degraded_chunks = 0
    errors: list[str] = []
    added_count = 0
    skipped_count = 0
    skipped_existing = 0
    skipped_claim_held = 0
    unconfirmed_existing = 0
    unconfirmed_writes = 0
    reference_time = datetime.now(timezone.utc)
    semaphore = get_write_semaphore()
    written_uuids: list[str] = []      # episodes this call made Graphiti create

    if job_id:
        update_upload_job(
            job_id,
            owner_id=user_id,
            stage="ingest",
            total_chunks=total_chunks,
            processed_chunks=0,
        )

    def on_rate_limit(sleep_seconds: float, attempt: int) -> None:
        if job_id:
            update_upload_job(
                job_id,
                owner_id=user_id,
                stage="rate_limited",
                message=f"Rate limited; retry in {sleep_seconds:.1f}s",
                retry_in_seconds=sleep_seconds,
                attempt=attempt,
            )

    for index, chunk in enumerate(chunks, start=1):
        chunk_fp = fingerprint(chunk)
        chunk_source = (
            f"{source_description} (part {index}/{total_chunks})"
            if total_chunks > 1
            else source_description
        )
        claim_token: str | None = None
        episode_uuid: str | None = None
        write_started = False
        chunk_uuid_start = len(written_uuids)

        try:
            await require_erasure_revision(graphiti, expected_revision, group_id=group_id)
            await require_group_writable(graphiti, group_id)    # pause only groups with unresolved derived objects
            if await episode_exists(graphiti, chunk_fp, chunk, group_id=group_id,
                                    origin_class=resolved_origin_class, user_id=user_id,
                                    source_description=source_description):
                if read_receipt is not None:
                    if not await merge_lineage_into_existing(graphiti, group_id=group_id, fingerprint=chunk_fp,
                                                              content=chunk, receipt=read_receipt, user_id=user_id):
                        raise UnconfirmedEpisodeIdentity("receipt lineage was not confirmed")
                skipped_count += 1
                skipped_existing += 1
                if job_id:
                    update_upload_job(job_id, owner_id=user_id, processed_chunks=index, stage="ingest")
                continue

            claim_token = await acquire_ingest_claim(
                graphiti,
                group_id=group_id,
                fingerprint=chunk_fp,
                expected_revision=expected_revision,
            )
            if not claim_token:
                # Another writer holds the claim: this call did not confirm the chunk.
                skipped_count += 1
                skipped_claim_held += 1
                if job_id:
                    update_upload_job(job_id, owner_id=user_id, processed_chunks=index, stage="ingest")
                continue

            async def write_episode():
                nonlocal write_started
                async with semaphore:
                    # Durable compare-and-set *before* the call: afterwards "no marker"
                    # proves Graphiti was never called for this claim. Raises
                    # IngestClaimLost (no write) if the claim was replaced meanwhile.
                    await require_erasure_revision(graphiti, expected_revision, group_id=group_id)
                    await require_group_writable(graphiti, group_id)       # re-check right before the call
                    previous = await live_previous_episode_uuids(graphiti, group_id, reference_time)
                    if read_receipt is not None:      # still before the attempt marker: a refusal here proves no write
                        await verify_read_receipt(graphiti, user_id=user_id, receipt_id=receipt_id,
                                                  source_ids=list(receipt_sources))
                    await mark_ingest_claim_write_attempt(
                        graphiti, group_id=group_id, fingerprint=chunk_fp, token=claim_token,
                        read_receipt=read_receipt, user_id=user_id)
                    if write_started:
                        # A previous attempt already reached Graphiti and its outcome is
                        # unknown: another add_episode could store the chunk twice.
                        raise AmbiguousGraphitiWrite("earlier attempt reached Graphiti; not repeating")
                    write_started = True
                    try:
                        return await graphiti.add_episode(
                            name=chunk_source[:100],
                            episode_body=chunk,
                            source_description=source_description,
                            reference_time=reference_time,
                            group_id=group_id,
                            **({} if previous is None else {"previous_episode_uuids": previous}),
                        )
                    except (openai.RateLimitError, GraphitiRateLimitError) as exc:
                        # Graphiti runs several model calls and database writes inside one
                        # add_episode; a rate-limit error does not prove nothing was stored,
                        # so it must not be retried here (the retry wrapper would call again).
                        raise AmbiguousGraphitiWrite(
                            f"{safe_type_name(exc)} from add_episode; write outcome unknown") from exc

            episode_result = await with_rate_limit_retry(
                write_episode,
                op_name=f"add_episode:upload:{index}",
                on_rate_limit=on_rate_limit,
            )
            try:
                episode = getattr(episode_result, "episode", episode_result)
                episode_uuid = (
                    dict.get(episode, "uuid") if _real_isinstance(episode, dict)
                    else getattr(episode, "uuid", None)
                )
            except BaseException:  # noqa: BLE001 - hostile episode object
                raise RuntimeError(
                    "Graphiti add_episode returned a malformed episode UUID") from None
            if not episode_uuid:
                raise RuntimeError("Graphiti add_episode returned no episode UUID")
            try:
                # str() coerced a list/int/bidi uuid into a dirty identity
                # that containment and the claim then carried verbatim.
                episode_uuid = _clean_label(episode_uuid, "episode_uuid")
            except ValueError:
                raise RuntimeError("Graphiti add_episode returned a malformed episode UUID") from None
            written_uuids.append(episode_uuid)
            await mark_ingest_claim_episode_created(
                graphiti, group_id=group_id, fingerprint=chunk_fp,
                token=claim_token, episode_uuid=episode_uuid,
            )

            safety = filter_graphiti_results(episode_result)
            degraded = safety.get("status") in (
                "DEGRADED_ERROR", "PARTIAL") or bool(
                safety["dropped_entities"] or safety["dropped_edges"]
                or safety.get("truncated_entities")
                or safety.get("truncated_edges")
            )
            if safety.get("status") == "DEGRADED_ERROR":
                # Validation itself raised: extraction quality is not established.
                warnings.append(
                    f"Chunk {index}: DEGRADED_ERROR — validation raised for "
                    f"{safety.get('errored_entities', 0)} entities and "
                    f"{safety.get('errored_edges', 0)} edges"
                )
            invalid_entities = safety["dropped_entities"] - safety.get("errored_entities", 0)
            invalid_edges = safety["dropped_edges"] - safety.get("errored_edges", 0)
            if invalid_entities or invalid_edges:
                warnings.append(
                    f"Chunk {index}: dropped {invalid_entities} entities "
                    f"and {invalid_edges} edges"
                )

            await finalize_episode_identity(
                graphiti,
                episode_uuid=episode_uuid,
                group_id=group_id,
                fingerprint=chunk_fp,
                claim_token=claim_token,
                user_id=user_id,
                origin_class=resolved_origin_class,
                ingest_quality="degraded" if degraded else "complete",
                content_sha256=hashlib.sha256(chunk.encode("utf-8")).hexdigest(),
                read_receipt=read_receipt,
            )
            if degraded:
                degraded_chunks += 1

            try:
                await require_erasure_revision(graphiti, expected_revision, group_id=group_id)
                embedding = await get_embedding(chunk[: get_config().app.max_embedding_chars])
                if embedding is not None:
                    await set_embedding(
                        graphiti,
                        None,
                        embedding,
                        episode_uuid=episode_uuid,
                        group_id=group_id,
                    )
            except Exception as exc:  # embedding is retrieval enhancement, not ingest authority
                _safe_log("warning", 
                    "Embedding post-processing failed for chunk %d: %s",
                    index,
                    safe_type_name(exc),
                )
                warnings.append(f"Chunk {index}: embedding unavailable")

            added_count += 1
        except UnconfirmedEpisodeIdentity:
            skipped_count += 1
            unconfirmed_existing += 1
            warnings.append(f"Chunk {index}: matching episode identity unconfirmed; reconciliation required")
        except asyncio.CancelledError:
            # Cancelled before the call: release (retry possible). After it: keep for
            # reconciliation. Bounded-shielded: settlement gets a budget to
            # complete while cancelled, but cannot hang the cancellation.
            if claim_token:
                await _bounded_settlement(_settle_unfinished_claim(
                    graphiti, group_id=group_id, fingerprint=chunk_fp, token=claim_token,
                    write_started=write_started, error_type="CancelledError"),
                    what="claim settlement")
                if write_started:
                    await _bounded_settlement(_contain_if_erased_meanwhile(
                        graphiti, group_id, expected_revision, written_uuids[chunk_uuid_start:],
                        claim_fingerprint=chunk_fp),
                        what="erasure containment")
            raise
        except Exception as exc:  # noqa: BLE001
            settled = "none"
            if claim_token:
                settled = await _bounded_settlement(_settle_unfinished_claim(
                    graphiti, group_id=group_id, fingerprint=chunk_fp, token=claim_token,
                    write_started=write_started, error_type=safe_type_name(exc)),
                    what="claim settlement") or (
                    "reconciliation" if write_started else "pending")
            _safe_log("error", "Ingest chunk %d/%d failed: %s", index, total_chunks, safe_type_name(exc))
            if _real_isinstance(exc, ReadReceiptStale) and episode_uuid:
                await _bounded_settlement(
                    _contain_stale_derivation(graphiti, episode_uuid),
                    what="stale-derivation containment")
            if write_started:
                await _bounded_settlement(
                    _contain_if_erased_meanwhile(graphiti, group_id, expected_revision,
                                                 written_uuids[chunk_uuid_start:],
                                                 claim_fingerprint=chunk_fp),
                    what="erasure containment")
            if write_started or settled == "reconciliation":
                # An attempt may have reached Graphiti: neither a failure nor a success.
                unconfirmed_writes += 1
                warnings.append(f"Chunk {index}: {safe_type_name(exc)}: write outcome unconfirmed")
            else:
                errors.append(f"Chunk {index}: {safe_type_name(exc)}")

        if job_id:
            update_upload_job(
                job_id,
                owner_id=user_id,
                stage="ingest",
                total_chunks=total_chunks,
                processed_chunks=index,
            )

    elapsed = perf_counter() - started
    if errors and added_count == 0 and skipped_count == 0 and unconfirmed_writes == 0:
        status = "error"
    else:
        status = "ok"

    warnings.extend(errors)

    _safe_log("info", 
        "Document ingest complete source=%r group=%s origin=%s added=%d skipped=%d total=%d elapsed=%.3fs",
        source_description,
        group_id,
        resolved_origin_class,
        added_count,
        skipped_count,
        total_chunks,
        elapsed,
    )
    result = {
        "status": status,
        "added": added_count,
        "skipped": skipped_count,
        "chunks": total_chunks,
        "elapsed": elapsed,
        "warnings": warnings,
        "degraded_chunks": degraded_chunks,
        "failed_chunks": len(errors),
        "skipped_existing": skipped_existing,
        "skipped_claim_held": skipped_claim_held,
        "unconfirmed_existing": unconfirmed_existing,
        "unconfirmed_writes": unconfirmed_writes,
        "completeness": _completeness(total_chunks, added_count, skipped_existing, len(errors),
                                      degraded_chunks, skipped_claim_held, unconfirmed_existing + unconfirmed_writes),
        "origin_class": resolved_origin_class,
    }
    # A receipt must not claim completion if an erasure happened in this group during the
    # operation (including after dedupe or the last chunk's commit).
    result["erasure_revision"] = expected_revision
    try:
        await require_erasure_revision(graphiti, expected_revision, group_id=group_id)
    except Exception:
        await _bounded_settlement(
            _contain_if_erased_meanwhile(graphiti, group_id, expected_revision, written_uuids),
            what="erasure containment")
        result["status"] = "ok"
        result["completeness"] = "unconfirmed"
        result["warnings"].append("Erasure revision could not be confirmed at completion")
    if job_id:
        from api.jobs import finish_upload_job
        finish_upload_job(job_id, result, owner_id=user_id, profile={"total_time": elapsed})
    return result


def _completeness(total: int, added: int, existing: int, failed: int, degraded: int,
                  claim_held: int, unconfirmed_existing: int = 0) -> str:
    """complete: every chunk confirmed stored (written now or already present), none degraded.
    unconfirmed: no chunk definitely failed or degraded here, but some (or all) are held by
    another in-flight writer, so this call can neither confirm nor deny them; also used when
    nothing was confirmed and at least one chunk is held elsewhere. failed: nothing confirmed
    and nothing held elsewhere. partial: some confirmed, some definitely failed/degraded."""
    counts = (total, added, existing, failed, degraded, claim_held, unconfirmed_existing)
    if any(type(c) is not int or c < 0 for c in counts) or total == 0:
        return "failed"  # nothing (or garbage) confirmed is never "complete"
    confirmed = added + existing
    uncertain = claim_held + unconfirmed_existing
    if confirmed == total and not failed and not degraded and not uncertain:
        return "complete"
    if uncertain and (confirmed == 0 or (not failed and not degraded)):
        return "unconfirmed"
    if confirmed == 0:
        return "failed"
    return "partial"


async def ingest_text_document_simple(
    graphiti,
    text: str,
    *,
    source_description: str = "uploaded_text",
    user_id: str | None = None,
) -> dict:
    """Backward-compatible alias; direct Neo4j episode creation has been removed."""
    return await ingest_text_document(
        graphiti,
        text,
        source_description=source_description,
        user_id=user_id,
        group_id=get_config().memory.knowledge_group_id,
    )


async def update_episode_metadata(graphiti, episode_uuid: str, metadata: dict):
    """Update an allow-listed set of episode metadata fields by exact UUID."""
    allowed_fields = {
        "conversation_id",
        "turn_index",
        "episode_kind",
        "is_correction",
        "summarized",
        "covers_turns",
        "summarized_turns",
        "summary_uuid",
    }
    episode_uuid = _clean_label(episode_uuid, "episode_uuid")
    # Exact dict/str only: a str-subclass key with a lying __format__
    # would otherwise be interpolated into the SET clause verbatim.
    if type(metadata) is not dict:
        raise ValueError("metadata must be a dict")
    if any(type(key) is not str for key in metadata):
        raise ValueError("metadata fields must be strings")
    unknown = set(metadata) - allowed_fields
    if unknown:
        # Count only: echoing every unknown key made a 5k-key dict a ~99k
        # char error message with attacker-chosen field names verbatim.
        raise ValueError(f"unsupported episode metadata fields: {len(unknown)} unknown")
    if not metadata:
        return {"status": "unchanged", "episode_uuid": episode_uuid}
    # Values were written verbatim: summarized="false" (truthy string),
    # turn_index=True and covers_turns="abc" all certified as exact.
    clean: dict = {}
    for key, value in metadata.items():
        if key in ("conversation_id", "summary_uuid"):
            clean[key] = _clean_label(value, key)
        elif key == "episode_kind":
            kind = _clean_label(value, key, max_len=64)
            if not re.fullmatch(r"[a-z0-9_-]+", kind):
                raise ValueError("invalid episode_kind")
            clean[key] = kind
        elif key == "turn_index":
            if type(value) is not int or not 0 <= value <= _MAX_TURN_INDEX:
                raise ValueError("invalid turn_index")
            clean[key] = value
        elif key in ("is_correction", "summarized"):
            if type(value) is not bool:
                raise ValueError(f"invalid {key}")
            clean[key] = value
        elif key == "covers_turns":
            # ASCII digits only: \d also matched Arabic-Indic/fullwidth
            # digits, storing a look-alike range no ASCII reader matches.
            if type(value) is not str or not re.fullmatch(r"[0-9]{1,10}-[0-9]{1,10}", value):
                raise ValueError("invalid covers_turns")
            start, end = (int(part) for part in value.split("-"))
            if end < start or end - start > _MAX_TURN_INDEX:
                raise ValueError("invalid covers_turns")
            clean[key] = value
        elif key == "summarized_turns":
            if type(value) not in (list, tuple):
                raise ValueError("invalid summarized_turns")
            if len(value) > 1000:
                raise ValueError("invalid summarized_turns")
            ids = [_clean_label(item, "summarized_turns entry") for item in value]
            if len(set(ids)) != len(ids):
                raise ValueError("invalid summarized_turns")
            clean[key] = ids
    metadata = clean

    params = {"uuid": episode_uuid, **metadata}
    assignments = ", ".join(f"e.{key} = ${key}" for key in metadata)
    result = await _execute(graphiti,
        f"MATCH (e:Episodic {{uuid:$uuid}}) WHERE {_LIVE_EPISODE} "
        f"SET {assignments} RETURN e.uuid AS uuid",
        **params,
    )
    if not _bounded_records(result, 1):
        raise LookupError(f"episode not found for metadata update: {episode_uuid}")
    return {"status": "updated", "episode_uuid": episode_uuid}


async def link_user_to_person_entity(
    graphiti,
    user_id: str,
    person_name: str,
):
    """Link the configured User to the one matching person Entity.

    No default person name (omitting it used to link anyone to «Сергей»),
    scoped to the personal group (a same-named knowledge/project entity must
    not become the identity), and ambiguity is reported, not LIMIT 1.
    """
    user_id = _clean_label(user_id, "user_id")
    person_name = _clean_label(person_name, "person_name", max_len=200)
    group_id = get_config().memory.personal_group_id
    found = await _execute(graphiti,
        f"""
        MATCH (u:User {{user_id:$user_id}})
        MATCH (e:Entity {{name:$person_name, group_id:$group_id}})
        WHERE coalesce(u.deleted, false) = false AND {_LIVE_EPISODE}
        RETURN e.uuid AS uuid
        LIMIT 2
        """,
        user_id=user_id,
        person_name=person_name,
        group_id=group_id,
    )
    found_records = _bounded_records(found)
    if not found_records:
        return {"status": "not_found", "user_id": user_id, "entity_name": person_name}
    if len(found_records) > 1:
        return {"status": "ambiguous", "user_id": user_id, "entity_name": person_name}
    result = await _execute(graphiti,
        f"""
        MATCH (u:User {{user_id:$user_id}})
        MATCH (e:Entity {{name:$person_name, group_id:$group_id}})
        WHERE coalesce(u.deleted, false) = false AND {_LIVE_EPISODE}
        MERGE (u)-[:IS]->(e)
        RETURN u.user_id AS user_id, e.name AS entity_name
        """,
        user_id=user_id,
        person_name=person_name,
        group_id=group_id,
    )
    if not _bounded_records(result, 1):
        return {"status": "not_found", "user_id": user_id, "entity_name": person_name}
    return {"status": "linked", "user_id": user_id, "entity_name": person_name}
