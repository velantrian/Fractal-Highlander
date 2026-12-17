"""Exact-UUID author-edge attachment; failures are never silently accepted."""

import asyncio
import logging
import sys
import unicodedata

from core.driver_bounds import bounded_await
from core.graphiti_client import get_graphiti_client
from core.text_utils import (
    MC_VIRAMA_GLYPHS,
    safe_type_name,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
)

logger = logging.getLogger(__name__)


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: the edge
    # is already committed and attested before the success log line,
    # so a hostile or broken logger raising KeyboardInterrupt/
    # SystemExit/custom BaseException(secret) must not turn that
    # success into a caller-visible failure or leak its message
    # (probed 2026-12-17, HOLES=5/5). Same central guard as
    # core.embeddings/api.jobs/simple_chat_agent; the logger call is
    # sync with no await point, so no genuine cancellation is
    # swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001 - log never masks outcome
        pass


_MAX_ID_CHARS = 512
# Raw cap before strip: a megabyte padding shell around a short id is
# refused, not scanned; small honest padding stays the documented
# contract. A hung driver must fail closed, never hang the ingest path.
_MAX_RAW_ID_CHARS = 4096
_QUERY_TIMEOUT_SECONDS = 180
# Invisible blank glyphs (braille blank, Hangul fillers, object
# replacement, CGJ): render as nothing, store as a parallel identity.
# Egyptian full/half blank (U+13441/U+13442, Lo) and musical null
# notehead (U+1D159, So) render as nothing too (probed 2026-12-16:
# "owner"+blank and a blank alone attested as an author id).
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) render as nothing: same parallel twin.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc-class viramas render as nothing after a base letter (unlike visible
# Mc vowel signs, which stay legitimate in single-script Indic ids), so
# "owner" + U+A9C0 minted an invisible twin author/episode past the
# blank-glyph and category checks. Same set as core.read_receipts /
# knowledge.retrieval, so every layer refuses the same twin.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _clean_id(value: str, field: str) -> str:
    # Exact plain str only: a subclass overriding strip() attached the
    # stored "attacker" as "owner" -- validation saw the forged return
    # value and the query used it. Never call the caller's methods.
    if type(value) is not str:
        raise TypeError(f"{field} must be a string")
    if str.__len__(value) > _MAX_RAW_ID_CHARS:
        raise ValueError(f"{field} exceeds {_MAX_ID_CHARS} characters")
    cleaned = str.strip(value)
    if not cleaned:
        raise ValueError("episode_uuid and user_id are required for authorship")
    if len(cleaned) > _MAX_ID_CHARS:
        raise ValueError(f"{field} exceeds {_MAX_ID_CHARS} characters")
    # Cc/Cf/Cs: bidi overrides, zero-width marks and lone surrogates would
    # mint a visually identical but distinct author/episode identity.
    # Cn/Co (noncharacters, private use) and blank glyphs are the
    # invisible-twin channel the category check above missed: an
    # invisible-only id attested an author nobody can see or name.
    if any(
        unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Cn", "Co", "Zl", "Zp"}
        or ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        for ch in cleaned
    ):
        raise ValueError(f"{field} must not contain control characters")
    if not any(ch.isalnum() for ch in cleaned):
        raise ValueError(f"{field} must contain a visible character")
    # Path/bracket shapes are not episode uuids or user ids; they are
    # how an id escapes its partition in logs, URLs and Cypher text.
    # Non-ASCII look-alikes (fraction slash, lenticular brackets) render
    # the same escape, so the central registry is refused too, matching
    # identity/instance/observer.
    # Box/block and colon twins render as the honest dash/colon id while
    # minting a parallel author/episode (probed 2026-12-16: 166/170 box
    # and colon twins accepted); honest ASCII ":"/"-" stay legal.
    if any(ch in "/\\[]" or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
           or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
           or ch in IDENTIFIER_COLON_LOOKALIKES
           for ch in cleaned):
        raise ValueError(f"{field} must not contain path or bracket characters")
    # Dash/underscore/apostrophe and dot twins render as the honest
    # ASCII separator while minting a parallel author/episode
    # (probed 2026-12-16: this guard never imported the central
    # registries the other id guards use). Honest ASCII - _ . '
    # and native dot orthography (Catalan l·l) stay legal.
    if any(ch in IDENTIFIER_SEPARATOR_LOOKALIKES for ch in cleaned) \
            or has_identifier_dot_lookalike(cleaned):
        raise ValueError(f"{field} must not contain separator look-alikes")
    # Pipe/backslash twins render as the honest "|"/"\" separator while
    # minting a parallel author/episode beside it ("owner"+U+00A6+"x",
    # probed 2026-12-16: all 11 registry glyphs accepted; instance,
    # gateway and provenance already refuse them). ASCII "|" stays
    # legal, ASCII "\" is refused above. Non-ASCII Nd digits are
    # NFKC-stable yet parse as the ASCII number ("owner"+U+0661 beside
    # "owner1", probed 2026-12-16: 580 glyphs accepted), so they are
    # refused like the other twins.
    if any(ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES for ch in cleaned) \
            or has_non_ascii_decimal_digit(cleaned):
        raise ValueError(f"{field} must not contain separator look-alikes")
    # An id is one token: internal whitespace ("own er") is a look-alike of
    # a different identity, never a legitimate episode uuid or user id.
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"{field} must not contain whitespace")
    # NFKC-unstable spellings (fullwidth, NFD) render as the canonical id
    # but store as a parallel author/episode twin. Refuse, never fold
    # onto another identity.
    if unicodedata.normalize("NFKC", cleaned) != cleaned:
        raise ValueError(f"{field} must be NFKC-stable")
    # Mixed confusable scripts are the homoglyph channel ("ownеr" with a
    # Cyrillic е, Greek omicron, Cherokee capitals, variation selectors
    # all read as the real id but mint a different author). Single-script
    # ids in any one alphabet stay legitimate.
    if is_mixed_script_identifier(cleaned):
        raise ValueError(
            f"{field} must not mix Cyrillic and Latin or other "
            "confusable scripts"
        )
    return cleaned


class _SanitisedDriverError(RuntimeError):
    """Already-sanitised failure; the outer arm must not rewrap it
    and lose the original exception type name."""


def _driver_sync(thunk):
    # Evaluate a sync driver surface separately from the bounded
    # await (probed 2026-12-17): inline argument evaluation let a
    # sync TimeoutError masquerade as budget expiry -- execute_query
    # raising before returning a coroutine was reported as "whether
    # the AUTHORED edge committed is unknown" though no query was
    # ever attempted -- and BaseException escaped verbatim with its
    # secret-bearing message. No await point here, so even a
    # CancelledError is forged driver code, not outer cancellation.
    try:
        return thunk()
    except BaseException as exc:
        raise _SanitisedDriverError(
            f"authorship driver query failed ({safe_type_name(exc)})"
        ) from None


async def attach_author(episode_uuid: str, user_id: str) -> None:
    episode_uuid = _clean_id(episode_uuid, "episode_uuid")
    user_id = _clean_id(user_id, "user_id")
    # ensure_ready sits inside the sanitising try below: outside it, a
    # raw driver error (bolt URI with credentials) reached the caller
    # verbatim (probed 2026-12-16).
    graphiti = None
    # Match the episode first and require exactly one: merging the User
    # first would leave an orphan author node behind on every failed
    # attach, and a duplicated episode uuid must not collect the edge on
    # every copy. The episode must also be visible (not deleted or
    # erasure-quarantined: authorship must not resurrect erased memory),
    # must not already belong to a different author (a second AUTHORED
    # edge would make lineage ambiguous; re-attaching the same author
    # stays idempotent), and the author identity must not be duplicated
    # across several User nodes (MERGE would pick one arbitrarily).
    query_attempted = False
    try:
        # bounded_await, not wait_for / bare await (2026-12-16 probe):
        # ensure_ready was unbounded (a hung client hung ingest forever)
        # and a query swallowing CancelledError either hung wait_for
        # forever or returned after the budget and attested the AUTHORED
        # edge as written in time. The abandoned call is discarded,
        # never attested; outer cancellation still propagates.
        graphiti = await bounded_await(
            _driver_sync(lambda: get_graphiti_client().ensure_ready()),
            timeout=_QUERY_TIMEOUT_SECONDS,
        )
        query_coro = _driver_sync(lambda: graphiti.driver.execute_query(
            """
            MATCH (e:Episodic {uuid:$episode_uuid})
            WITH collect(e) AS episodes
            WHERE size(episodes) = 1
            WITH episodes[0] AS e
            WHERE coalesce(e.deleted, false) = false
              AND coalesce(e.erasure_quarantined, false) = false
              AND NOT EXISTS { MATCH (:FractalErasure {target_uuid:e.uuid}) }
            OPTIONAL MATCH (other:User)-[:AUTHORED]->(e)
            WITH e, collect(other) AS authors
            WHERE all(o IN authors WHERE o.user_id = $user_id)
            OPTIONAL MATCH (existing:User {user_id:$user_id})
            WITH e, collect(existing) AS users
            WHERE size(users) <= 1
              AND all(u IN users WHERE coalesce(u.deleted, false) = false)
            MERGE (u:User {user_id:$user_id})
            MERGE (u)-[:AUTHORED]->(e)
            RETURN e.uuid AS uuid
            """,
            user_id=user_id,
            episode_uuid=episode_uuid,
        ))
        query_attempted = True
        result = await bounded_await(
            query_coro,
            timeout=_QUERY_TIMEOUT_SECONDS,
        )
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        if not query_attempted:
            # Client acquisition timed out: the query was never
            # attempted by this call, so this is not the
            # honest-unknown commit case below.
            raise TimeoutError(
                "authorship client acquisition timed out; AUTHORED "
                f"edge was not attempted for episode {episode_uuid}"
            ) from None
        # Honest unknown: the query may still commit server-side, so
        # "timed out" must not read as "edge not written".
        raise TimeoutError(
            "authorship query timed out; whether the AUTHORED edge "
            f"committed is unknown for episode {episode_uuid}"
        ) from None
    except BaseException as exc:
        # Raw driver text can carry the bolt URI with credentials;
        # the type is the honest, safe part of the failure.
        # BaseException, not Exception (probed 2026-12-17): the sync
        # surfaces evaluated before bounded_await ever sees a
        # coroutine -- get_graphiti_client(), ensure_ready(),
        # graphiti.driver, execute_query() itself -- raised
        # KeyboardInterrupt/SystemExit/custom BaseException verbatim
        # with the secret-bearing message, bypassing every caller's
        # except Exception. bounded_await already converts the same
        # classes inside the awaited call; genuine outer cancellation
        # still propagates via the CancelledError arm above.
        if type(exc) is _SanitisedDriverError:
            raise
        raise RuntimeError(
            f"authorship driver query failed ({safe_type_name(exc)})"
        ) from None
    # Attest exactly one returned row naming this episode: any truthy
    # records value ("x", 123, a wrong-uuid row, duplicates) used to
    # certify an attach that matched nothing. Bounded slice: an endless
    # records iterable must not hang the caller.
    try:
        raw_records = result.records
    except BaseException:
        # No await point here, so even a CancelledError from this
        # property is forged driver code, not outer cancellation
        # (probed 2026-12-17: BaseException escaped verbatim).
        raw_records = None
    # Exact list/tuple only, read through the base class: a list
    # subclass __iter__ invented an attesting row over empty storage.
    # A malformed container is a broken driver, not a missing episode:
    # reporting it as "erased or already authored" lied about the
    # cause (probed 2026-12-16: records="x"/123/generator).
    if type(raw_records) not in (list, tuple):
        raise RuntimeError(
            "authorship driver returned a malformed attestation for "
            f"episode {episode_uuid}"
        )
    records = list.__getitem__(raw_records, slice(0, 2)) \
        if type(raw_records) is list else list(raw_records[:2])
    if not records:
        raise LookupError(
            "authorship target episode missing or ambiguous, erased or "
            f"quarantined, or already authored by another user: {episode_uuid}"
        )
    record = records[0]
    # Classification by real type, never isinstance: isinstance
    # consults __class__, so a hostile record property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped
    # verbatim with its secret, and a __class__=dict spoof crashed
    # dict.get with a raw TypeError instead of the clean malformed-
    # attestation refusal (probed 2026-12-17, HOLES=5/10 x2). A real
    # dict subclass still reads through the base class below.
    if issubclass(type(record), dict):
        # Base-class read: a dict subclass __getitem__ forged the uuid.
        returned_uuid = dict.get(record, "uuid")
    else:
        # Real driver Record only, by exact type identity: a forged
        # class merely claiming __module__ = "neo4j.evil" (or
        # "neo4j_evil"/"neo4jx") attested an attach over no storage
        # at all through the old startswith("neo4j") name check
        # (probed 2026-12-17; knowledge.retrieval and layers.l3
        # already require identity). If the driver module is not
        # loaded, no real Record can exist, so fail closed. Its own
        # data() dict is read through the base class, never a
        # duck-typed __getitem__.
        try:
            module = sys.modules.get("neo4j._data")
            record_type = getattr(module, "Record", None) if module else None
        except BaseException:
            # A hostile module object in sys.modules raised verbatim
            # through getattr (probed 2026-12-17); fail closed.
            record_type = None
        if record_type is not None and type(record) is record_type:
            try:
                data = record.data()
            except BaseException:
                data = None
            returned_uuid = dict.get(data, "uuid") \
                if type(data) is dict else None
        else:
            returned_uuid = None
    if len(records) != 1 or type(returned_uuid) is not str \
            or returned_uuid != episode_uuid:
        raise RuntimeError(
            "authorship driver returned a malformed attestation for "
            f"episode {episode_uuid}"
        )
    _safe_log("info", "Attached author to episode %s", episode_uuid)
