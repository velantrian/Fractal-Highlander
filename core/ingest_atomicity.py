"""App-level ingest claims and exact-UUID finalization.

This layer does not pretend to make Graphiti's internal write transaction part of
our transaction. It closes Fractal-side concurrent duplicate races and makes
post-Graphiti fingerprint/group/authorship/origin finalization atomic.
"""

from __future__ import annotations

import asyncio
import hashlib
import unicodedata
import uuid
from datetime import datetime, timedelta, timezone

from neo4j.exceptions import ConstraintError

from core.driver_bounds import bounded_await
from core.erasure_guard import (
    ErasureFenceChanged, LOCK_ERASURE_CONTROL, OPEN_TOMBSTONE,
    UNSETTLED_INGEST, ensure_erasure_constraints, recall_group_hold,
)
from core.read_receipts import MAX_SOURCES as _MAX_RECEIPT_SOURCES
from core.read_receipts import SOURCES_STILL_HOLD, VerifiedReceipt
from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES, MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike, is_mixed_script_identifier,
)


VALID_ORIGIN_CLASSES = {"owner", "agent_derived", "untrusted", "system"}

# Trust is monotonic: reclassification may only keep or lower it, never
# upgrade an untrusted/agent-derived episode into owner/system evidence.
_ORIGIN_RANK = {"untrusted": 0, "agent_derived": 1, "system": 2, "owner": 3}
_ORIGIN_RANK_CYPHER = (
    "CASE e.origin_class WHEN 'owner' THEN 3 WHEN 'system' THEN 2 "
    "WHEN 'agent_derived' THEN 1 WHEN 'untrusted' THEN 0 ELSE -1 END"
)
_MAX_ID_CHARS = 512
# Raw cap BEFORE NFC/plain-copy: a multi-megabyte id was normalised whole
# before the 512-char cap ever saw it (probed 2026-12-16). 4096 raw chars
# still admits every honest decomposed spelling of a 512-char id and
# absurd-but-harmless padding; beyond that is a scan, not an identity.
_MAX_RAW_ID_CHARS = 4096
# A hung driver must not hang claim/finalize forever: every query here is
# one small indexed statement, 30s is generous (chat_persistence pattern).
QUERY_TIMEOUT_SECONDS = 30.0

# Glyphs that render blank but are neither whitespace nor Cf, so the
# category check below alone let "personal"+U+2800 mint a parallel
# claim namespace rendering as "personal" (same set as config /
# memory_ops). Co (private use) and Cn (noncharacters/unassigned)
# render as blank or .notdef boxes and twin the same way.
# Mc viramas / musical stems are category Mc yet render as nothing on
# a Latin/Cyrillic base, so they twin a claim/user id the same way.
# Egyptian full/half blank (U+13441/U+13442, Lo) and musical null
# notehead (U+1D159, So) render as nothing too (probed 2026-12-16:
# "personal"+blank attested as a claim namespace, blank alone as id).
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159") | MC_VIRAMA_GLYPHS
# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) render as nothing: same parallel twin.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Visual-twin identity (same registries as access_gate/memory_ops/
# persist_outcomes, probed 2026-12-16): exact claim keys let
# "Personal"/"personal", "l1"/"I1", "ace"/all-Cyrillic "асе" (group
# or fingerprint) acquire two claims for one visually identical
# ingest, bypassing dedupe, and twin group spellings attested in one
# receipt. Upper twins fold before casefold so В/B, Н/H survive;
# same-script l/i->1, o->0 fold too. S/5, Z/2, B/8, rn/m, cl/d stay
# distinct; a single twin-shaped id stays valid. Stored group /
# fingerprint / claim_key stay verbatim -- folding claim_key itself
# would change every real stored key ("personal:..." ->
# "pers0na1:...") and orphan existing PENDING/COMMITTED claims, so
# only an auxiliary claim_skeleton_key folds, under its own unique
# constraint (persist_outcomes pattern: folded dedupe key, verbatim
# stored spelling, twin never operates the stored claim).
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


def _real_isinstance(value, types) -> bool:
    """isinstance by real type only, never consulting ``__class__``.

    A hostile ``__class__`` property raising KeyboardInterrupt/
    SystemExit/custom BaseException escaped verbatim (with its
    message) through every raw isinstance site here (2026-12-17
    probe, 28/29), ``__class__`` spoofs crashed base-class reads,
    and a bool spoof was accepted as authoritative_fact. Honest
    subclasses still pass and are read via the base class; spoofs
    attest nothing. Same guard as core.memory_ops.
    """
    return issubclass(type(value), types)


def _identity_key(value: str) -> str:
    return unicodedata.normalize("NFKC", value.translate(_SKELETON_UPPER)) \
        .translate(_SKELETON_UPPER).casefold() \
        .translate(_SKELETON).translate(_SAME_SCRIPT)


def _has_forbidden_chars(value: str) -> bool:
    # Cc/Cf/Cs/Zl/Zp: newline log forging, bidi/zero-width look-alike
    # identities and lone surrogates must never mint a distinct
    # claim/user/episode id (Zl/Zp render as line breaks in logs).
    return any(ch in _BLANK_GLYPHS or ch in _FORMAT_MN
               or unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp", "Co", "Cn"}
               for ch in value)


def _has_visible_base(value: str) -> bool:
    # An id needs a visible letter/number/symbol base: invisible-only
    # and punctuation-only ids attest a phantom identity. Emoji (So)
    # and Cyrillic/accented letters stay legit.
    # L/N/So only: a bare currency/math symbol («$», «+») is a phantom
    # identity, while $100 and ☀ stay legal.
    return any(ch not in _BLANK_GLYPHS
               and (unicodedata.category(ch)[0] in "LN"
                    or unicodedata.category(ch) == "So")
               for ch in value)


async def _execute(graphiti, query: str, **params):
    """One bounded driver query; failure attests nothing, leaks nothing.

    Raw driver errors can carry the bolt URI with credentials, and a hung
    (or cancellation-swallowing) driver hung claim/finalize forever
    (probed 2026-12-16). bounded_await bounds even a swallowing driver;
    timeout/driver error is a clean RuntimeError. ConstraintError keeps
    its type -- acquire_ingest_claim relies on it as "existing claim"
    evidence -- but not its raw message. Cancellation propagates.
    """
    try:
        result = await bounded_await(
            graphiti.driver.execute_query(query, **params),
            timeout=QUERY_TIMEOUT_SECONDS)
    except asyncio.CancelledError:
        raise
    except ConstraintError:
        raise ConstraintError("graph query failed") from None
    except BaseException:
        # bounded_await already converts BaseException raised *inside*
        # the awaitable, but evaluating graphiti.driver.execute_query(...)
        # is synchronous caller-side code: a hostile driver property or
        # execute_query raising KeyboardInterrupt/SystemExit/custom
        # BaseException escaped verbatim with its message (bolt URI
        # credentials) and could kill the process (probed 2026-12-17:
        # 12/12 sync shapes leaked; provenance_persistence pattern).
        # Same tradeoff as driver_bounds: an untrusted driver must not
        # own process death; genuine outer cancellation still arrives
        # as CancelledError at the await and propagates above.
        raise RuntimeError("graph query failed") from None
    return _Result(_records_of(result))


class _Result:
    """Normalised driver result: ``records`` is a plain tuple of <=2 rows.

    Every query in this module attests on emptiness, the first row, or
    exactly-one (read_ingest_claim); retaining two rows preserves all
    three judgements without trusting a driver-sized container.
    """

    __slots__ = ("records",)

    def __init__(self, records):
        self.records = records


def _records_of(result) -> tuple:
    # result.records is driver-controlled sync surface (probed
    # 2026-12-17: 10/10 shapes): a hostile property / list subclass
    # raised KeyboardInterrupt/SystemExit/custom BaseException verbatim
    # past every caller, and records="x" / 123 was truthy, so bool()
    # attested a release/discard/mark that never happened. Exact
    # list/tuple only; anything else attests nothing. No await point,
    # so even a forged CancelledError is malformed driver output.
    try:
        records = result.records
    except BaseException:
        raise RuntimeError("graph query failed") from None
    if type(records) not in (list, tuple):
        raise RuntimeError("graph query failed")
    return tuple(records[:2])


def _row_get(row, key: str):
    # Row .get is the same driver-controlled sync surface: hostile
    # get() leaked BaseException with its message, and a non-mapping
    # row crashed read_ingest_claim with a raw AttributeError.
    try:
        return row.get(key)
    except BaseException:
        raise RuntimeError("graph query failed") from None


async def ensure_ingest_claim_constraint(graphiti) -> None:
    await _execute(graphiti,
        """
        CREATE CONSTRAINT fractal_ingest_claim_unique IF NOT EXISTS
        FOR (c:FractalIngestClaim)
        REQUIRE c.claim_key IS UNIQUE
        """
    )
    # Skeleton twin of an existing claim must not acquire a second
    # claim for the same visually identical ingest: the folded key
    # is unique, claim_key/group/fingerprint stay verbatim. Legacy
    # claims minted before this property existed carry no
    # claim_skeleton_key (null is unconstrained), so a twin of a
    # legacy COMMITTED claim can still acquire until a backfill
    # migration stamps existing claims -- named open, not hidden.
    await _execute(graphiti,
        """
        CREATE CONSTRAINT fractal_ingest_claim_skeleton_unique IF NOT EXISTS
        FOR (c:FractalIngestClaim)
        REQUIRE c.claim_skeleton_key IS UNIQUE
        """
    )


def _plain(value) -> str:
    # A str subclass can lie in strip()/__contains__/__iter__/__len__:
    # EvilStr("a:b c") validated as "clean" while its stored characters
    # (what the driver receives) carried the separator. Rebuild the
    # exact stored characters as a plain str before any check, and
    # only ever hand the plain value downstream.
    return str.__str__(value)


def _clean_part(value, field: str) -> str:
    # ":" is the key separator: allowing it inside a part makes
    # ("a:b", "c") and ("a", "b:c") the same claim, so one namespace
    # could block or release another namespace's ingest.
    if not _real_isinstance(value, str):
        raise ValueError(f"{field} must be a non-empty string")
    # Raw length before the plain copy/NFC (str.__len__ bypasses subclass
    # lies): a 5M-char part was normalised whole before any cap saw it.
    if str.__len__(value) > _MAX_RAW_ID_CHARS:
        raise ValueError(f"{field} exceeds {_MAX_ID_CHARS} characters")
    # NFC first: decomposed "cafe\u0301" stored raw was a parallel
    # claim namespace twin of composed "caf\u00e9"; fold to canonical.
    value = unicodedata.normalize("NFC", _plain(value))
    if not value.strip() or not _has_visible_base(value):
        raise ValueError(f"{field} must be a non-empty string")
    if len(value) > _MAX_ID_CHARS:
        raise ValueError(f"{field} exceeds {_MAX_ID_CHARS} characters")
    if ":" in value or any(ch.isspace() for ch in value) or _has_forbidden_chars(value):
        raise ValueError(f"{field} must not contain ':' or whitespace")
    if any(ch in "/\\[]" or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
        # Box/colon separator twins (central registries): render as
        # "velan|x"/"velan:x" yet keyed a parallel id beside it.
        or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
        or ch in IDENTIFIER_COLON_LOOKALIKES
        # Dash/underscore/apostrophe twins: "personal"+U+2010+"x" minted
        # a parallel claim namespace beside "personal-x", which identity/
        # config already refuse (probed 2026-12-16). ASCII "-"/"_"/"'"
        # stay legal; dot twins likewise ("fp"+U+00B7+"1" beside "fp.1",
        # native orthography kept by the predicate).
        or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
           for ch in value) or has_identifier_dot_lookalike(value):
        # Path/bracket shapes (and their fraction-slash / lenticular /
        # bracket-piece look-alikes) render as a partition escape in
        # logs, URLs and Cypher text; authorship/erasure_guard refuse
        # them for the same group ids, so a claim minted here could
        # never be erased there.
        raise ValueError(f"{field} must not contain path or bracket characters")
    if is_mixed_script_identifier(value):
        # Cyrillic look-alike inside a Latin group/fingerprint mints a
        # parallel claim namespace that renders as the real one.
        raise ValueError(f"{field} must not mix Cyrillic and Latin letters")
    return value


def claim_key(group_id: str, fingerprint: str) -> str:
    return f"{_clean_part(group_id, 'group_id')}:{_clean_part(fingerprint, 'fingerprint')}"


def _claim_skeleton_key(group_id: str, fingerprint: str) -> str:
    # Parts cannot contain ":", and folding never mints one from a
    # clean part, so the joined folded key is unambiguous; any
    # residual collision only refuses a claim (fail closed).
    return (f"{_identity_key(_clean_part(group_id, 'group_id'))}:"
            f"{_identity_key(_clean_part(fingerprint, 'fingerprint'))}")


def _clean_id(value, field: str) -> str:
    if not _real_isinstance(value, str):
        raise ValueError(f"{field} must be a non-empty string")
    # Raw cap before plain copy/NFC/strip: 100k chars of padding around a
    # short id were normalised and scanned whole, then accepted.
    if str.__len__(value) > _MAX_RAW_ID_CHARS:
        raise ValueError(f"{field} must be a clean id of at most {_MAX_ID_CHARS} characters")
    value = unicodedata.normalize("NFC", _plain(value))
    if not value.strip() or not _has_visible_base(value.strip()):
        raise ValueError(f"{field} must be a non-empty string")
    cleaned = value.strip()
    if (len(cleaned) > _MAX_ID_CHARS or _has_forbidden_chars(cleaned)
            or any(ch.isspace() for ch in cleaned)
            or any(ch in "/\\[]" or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
                # Box/colon separator twins (central registries): render as
                # "velan|x"/"velan:x" yet keyed a parallel id beside it.
                or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
                or ch in IDENTIFIER_COLON_LOOKALIKES
                # Dash/dot twins mint the same parallel id beside the
                # honest "ep-1"/"ep.1" (probed 2026-12-16).
                or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
                   for ch in cleaned)
            or has_identifier_dot_lookalike(cleaned)
            or is_mixed_script_identifier(cleaned)):
        # Internal whitespace / Zl/Zp / homoglyph variants of a user id
        # MERGE a parallel User node in finalize; padding strip is the
        # one documented cleaning (cleaned token is what reaches driver).
        raise ValueError(f"{field} must be a clean id of at most {_MAX_ID_CHARS} characters")
    return cleaned


def _clean_token(value) -> str:
    return _clean_id(value, "token")


def _clean_choice(value, valid: set, field: str) -> str:
    # An EqStr with lying __hash__/__eq__ once matched "owner" in the
    # valid set (and took its rank) while its stored characters —
    # what the driver persists — said something else entirely.
    if not _real_isinstance(value, str) or _plain(value) not in valid:
        raise ValueError(f"invalid {field}")
    return _plain(value)


def _inert_error_type(value) -> str:
    # Slice the stored characters, not a subclass __getitem__ lie,
    # and only the first 120: a 20M-char error type once scanned for
    # 2.6s to keep 120 chars. Zl/Zp are line breaks in logs, so they
    # are inerted like Cc/Cf/Cs.
    stored = str.__getitem__(value, slice(0, 120))
    return "".join(
        ch if ch not in _BLANK_GLYPHS and ch not in _FORMAT_MN
        and unicodedata.category(ch) not in
        {"Cc", "Cf", "Cs", "Zl", "Zp", "Co", "Cn", "Me"}
        and not (0xFE00 <= ord(ch) <= 0xFE0F or 0xE0100 <= ord(ch) <= 0xE01EF)
        else " "
        for ch in stored)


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
    # Exact type: a VerifiedReceipt subclass overriding checks() once
    # injected lineage text that was never verified into the atomic
    # statement, with empty sources. Only the real class's own
    # re-validation of its sources may attest.
    if type(read_receipt) is not VerifiedReceipt:
        raise ValueError("read_receipt must be a VerifiedReceipt")
    receipt_id = read_receipt.receipt_id
    if not _real_isinstance(receipt_id, str) or _plain(receipt_id) != _plain(receipt_id).strip():
        raise ValueError("invalid read_receipt receipt_id")
    receipt_id = _clean_id(receipt_id, "receipt_id")
    revision = read_receipt.revision
    if type(revision) is not int or not 0 <= revision <= 10**12:
        raise ValueError("invalid read_receipt revision")
    source_ids = read_receipt.source_ids
    # Exact tuple/list: a list subclass lying in __len__/__iter__ hid
    # extra source ids from the bound and the coverage check.
    if (type(source_ids) not in (tuple, list) or not source_ids
            or len(source_ids) > _MAX_RECEIPT_SOURCES):
        raise ValueError("invalid read_receipt source_ids")
    plain_ids = []
    for source_id in source_ids:
        if not _real_isinstance(source_id, str) or _plain(source_id) != _plain(source_id).strip():
            raise ValueError("invalid read_receipt source_id")
        plain_ids.append(_clean_id(source_id, "source_id"))
    # Skeleton-distinct, not only exact: twin source ids attested one
    # source twice (checks() already dedupes them, so coverage would
    # refuse too -- refuse here with the real reason).
    if len({_identity_key(i) for i in plain_ids}) != len(plain_ids):
        raise ValueError("invalid read_receipt source_ids")
    checks = VerifiedReceipt.checks(read_receipt)
    if type(checks) is not list or len(checks) != len(plain_ids):
        raise ValueError("read_receipt checks do not cover its source_ids")
    seen = set()
    # Skeleton key -> exact group spelling: the same exact group for
    # many sources is honest, but twin spellings ("Personal" beside
    # "personal") in one receipt attested two visually identical
    # scopes as distinct lineage (probed 2026-12-16).
    group_spellings: dict[str, str] = {}
    plain_checks = []
    for check in checks:
        if type(check) is not dict or set(check) != {"uuid", "type", "group_id", "text", "sha256"}:
            raise ValueError("invalid read_receipt check")
        kind = _plain(check["type"]) if _real_isinstance(check["type"], str) else None
        if kind not in {"Episodic", "Entity"} or not _real_isinstance(check["text"], str):
            raise ValueError("invalid read_receipt check")
        # group_id may legitimately be None (receipts attest such
        # sources); anything else must be a clean plain part.
        group_id = None if check["group_id"] is None else _clean_part(
            check["group_id"], "group_id")
        if group_id is not None:
            spelling = group_spellings.setdefault(
                _identity_key(group_id), group_id)
            if spelling != group_id:
                raise ValueError("read_receipt source groups are skeleton twins")
        uuid = _clean_id(check["uuid"], "source_id")
        seen.add(uuid)
        plain_text = _plain(check["text"])
        # sha256 recomputed from the exact plain text, never trusted
        # from the check dict: the atomic statement binds it against
        # the digest stored at receipt issue, proving this source and
        # this delivered text were in that receipt.
        plain_checks.append({"uuid": uuid, "type": kind,
                             "group_id": group_id, "text": plain_text,
                             "sha256": hashlib.sha256(
                                 plain_text.encode("utf-8")).hexdigest()})
    if seen != set(plain_ids):
        raise ValueError("read_receipt checks do not cover its source_ids")
    return plain_checks, receipt_id, revision, plain_ids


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
    if _real_isinstance(ttl_seconds, bool) or not _real_isinstance(ttl_seconds, int):
        raise ValueError("ttl_seconds must be an int between 30 seconds and 7 days")
    # Plain int before the range check: a lying int subclass __le__
    # could pass the bound while timedelta stored another lifetime.
    ttl_seconds = int.__int__(ttl_seconds)
    if not 30 <= ttl_seconds <= 7 * 24 * 3600:
        raise ValueError("ttl_seconds must be an int between 30 seconds and 7 days")
    group_id = _clean_part(group_id, "group_id")
    fingerprint = _clean_part(fingerprint, "fingerprint")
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
            result = await _execute(graphiti,
                LOCK_ERASURE_CONTROL + """
                WHERE $expected_revision IS NULL OR NOT EXISTS {
                    MATCH (t:FractalErasure {group_id:$group_id}) WHERE t.revision > $expected_revision }
                CREATE (c:FractalIngestClaim {
                    claim_key:$claim_key,
                    claim_skeleton_key:$claim_skeleton_key,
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
                claim_skeleton_key=_claim_skeleton_key(group_id, fingerprint),
                group_id=group_id,
                fingerprint=fingerprint,
                token=token,
                now=now.isoformat(),
                expires=expires.isoformat(),
                expected_revision=expected_revision,
            )
            if not result.records:
                raise ErasureFenceChanged("ingest claim not admitted: an erasure in this group happened meanwhile")
            if _row_get(result.records[0], "token") != token:
                # str(None)=='None' once attested a claim the writer does
                # not hold; only the exact token we minted is proof.
                raise RuntimeError("ingest claim token mismatch: claim not attested")
            return token
        except ConstraintError:
            # Only a uniqueness conflict is evidence of an existing claim
            # (exact claim_key or its skeleton twin). Database outages,
            # auth errors, and query failures must propagate. Discard
            # stays exact-key only: a twin spelling never replaces the
            # stored claim, even an expired unattempted one -- the
            # honest spelling can still discard and re-acquire it.
            if not await _discard_unattempted_expired_claim(graphiti, key, now):
                return None
    return None


async def _discard_unattempted_expired_claim(graphiti, key: str, now: datetime) -> bool:
    """Delete an expired claim only if no write attempt was ever recorded.

    The SET takes the node's write lock first, so the conditions below are read
    after any concurrent write-attempt marker has committed.
    """
    result = await _execute(graphiti,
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
    group_id = _clean_part(group_id, "group_id")
    fingerprint = _clean_part(fingerprint, "fingerprint")
    if user_id is not None:
        user_id = _clean_id(user_id, "user_id")
    checks, receipt_id, receipt_revision, _source_ids = _receipt_params(read_receipt)
    result = await _execute(graphiti,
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
    attempts = _row_get(result.records[0], "attempts")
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
    result = await _execute(graphiti,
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
    result = await _execute(graphiti,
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
    if not _real_isinstance(error_type, str):
        raise ValueError("error_type must be a string")
    error_type = _inert_error_type(error_type)
    result = await _execute(graphiti,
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
    result = await _execute(graphiti,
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
        return cleaned if _real_isinstance(value, str) and cleaned == _plain(value) else None

    sha = _row_get(raw, "content_sha256")
    # Stored subclass strings can lie in len/__iter__/__eq__: judge
    # and echo only the plain stored characters, bounded first.
    if _real_isinstance(sha, str) and str.__len__(sha) == 64:
        sha = _plain(sha)
        if not all(ch in "0123456789abcdef" for ch in sha):
            sha = None
    else:
        sha = None
    error_type = _row_get(raw, "error_type")
    error_type = _inert_error_type(error_type) if _real_isinstance(error_type, str) else None

    def _stored_choice(value, valid):
        return _plain(value) if _real_isinstance(value, str) and str.__len__(value) <= 32 \
            and _plain(value) in valid else None

    row = {
        "state": _stored_choice(_row_get(raw, "state"), {
            "PENDING", "COMMITTED", "RECONCILIATION_REQUIRED"}),
        "episode_uuid": _inert_id(_row_get(raw, "episode_uuid")),
        "ingest_quality": _stored_choice(_row_get(raw, "ingest_quality"), {
            "complete", "degraded", "unknown"}),
        "content_sha256": sha,
        "error_type": error_type,
        "episode_live": _row_get(raw, "episode_live") is True,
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
    origin_class = _clean_choice(origin_class, VALID_ORIGIN_CLASSES, "origin_class")
    episode_uuid = _clean_id(episode_uuid, "episode_uuid")
    # Exact bool (bool has no subclasses): a __class__=bool spoof was
    # accepted and attested authoritative fact nobody granted.
    if type(authoritative_fact) is not bool:
        raise ValueError("authoritative_fact must be a bool")

    result = await _execute(graphiti,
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
    origin_class = _clean_choice(origin_class, VALID_ORIGIN_CLASSES, "origin_class")
    group_id = _clean_part(group_id, "group_id")
    fingerprint = _clean_part(fingerprint, "fingerprint")
    episode_uuid = _clean_id(episode_uuid, "episode_uuid")
    claim_token = _clean_id(claim_token, "claim_token")
    if user_id is not None:
        user_id = _clean_id(user_id, "user_id")
    ingest_quality = _clean_choice(
        ingest_quality, {"complete", "degraded", "unknown"}, "ingest quality")
    if content_sha256 is not None:
        # Plain stored characters only: a subclass lying in
        # len/__iter__ once attested a digest the driver never stored.
        content_sha256 = _plain(content_sha256) if _real_isinstance(content_sha256, str) \
            and str.__len__(content_sha256) == 64 else None
        if content_sha256 is None or any(
                ch not in "0123456789abcdef" for ch in content_sha256):
            # A garbage digest must not be persisted even at unknown
            # quality: later readers would treat it as a real digest.
            raise ValueError("content_sha256 must be a lowercase sha256 hex digest")
    if ingest_quality != "unknown" and content_sha256 is None:
        raise ValueError("exact content digest required for known ingest quality")
    checks, receipt_id, _receipt_revision, source_ids = _receipt_params(read_receipt)
    # Self-derived lineage is cyclic: the episode among its own
    # receipt sources (exact or skeleton twin) would chase itself
    # through erasure/derivation walks, as in chat recall.
    if _identity_key(episode_uuid) in {_identity_key(s) for s in source_ids}:
        raise ValueError("episode cannot be its own recall source")

    result = await _execute(graphiti,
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
