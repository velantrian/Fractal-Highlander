"""Exact-UUID persistence for non-authoritative provenance metadata.

Kept separate from ordinary episode metadata so provenance fields cannot broaden
or redefine the normal Graphiti episode write contract.

Values are validated before they reach the graph: provenance is the record
other layers trust to say where a derived artifact came from, so a bare
string must never be stored as a source list, a non-hex digest must never
pose as a payload hash, and ``authoritative_fact`` accepts only the literal
``False`` (``0`` is not a statement about authority).
"""

from __future__ import annotations

import asyncio
import re
import unicodedata

from core.driver_bounds import bounded_await

from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    FORMAT_MN_GLYPHS, MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES, MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike, is_mixed_script_identifier,
)

PROVENANCE_FIELDS = {
    "provenance_id",
    "provenance_activity",
    "provenance_agent",
    "payload_sha256",
    "derived_source_ids",
    "authoritative_fact",
}

_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")
_MAX_LABEL_CHARS = 512
_MAX_SOURCE_IDS = 100_000
_MAX_RAW_LABEL_CHARS = 10_000
_MAX_METADATA_KEYS = 64
# A hung driver must not hang provenance writes forever: each query here
# is one exact-UUID statement, 30s is generous (chat_persistence pattern).
QUERY_TIMEOUT_SECONDS = 30.0
# Blank glyphs Unicode classes as letters/symbols: they render as nothing
# yet mint an identifier twin of the visible one beside them.
_INVISIBLE_BLANKS = {"\u115f", "\u1160", "\u3164", "\uffa0", "\u2800", "\u303f", "\ufffc",
                     # Egyptian full/half blank + null notehead.
                     "\U00013441", "\U00013442", "\U0001d159"}
# Mc-class viramas render as nothing on their own and only kill a vowel
# after a base letter, so "agent" + U+A9C0 (Javanese pangkon) minted a
# parallel agent rendering as the honest one; the Mn/Me refusal in
# is_mixed_script_identifier never sees Mc. Ordinary Mc vowel signs
# (Devanagari and kin) stay legitimate. The two musical combining stems
# U+1D165/U+1D16D are the same invisible-twin shape.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _plain_str(value: str) -> str:
    # A str subclass can override strip/lower/__format__ and forge the
    # identity or digest it claims to carry (strip() -> "owner-agent",
    # lower() -> a valid digest, __format__ -> Cypher text). Rebuild a
    # plain str from the real stored characters, bypassing hooks.
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


def _is_str(value) -> bool:
    # isinstance consults __class__: a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped with its
    # secret verbatim (2026-12-17 probe: 16/18 across label/metadata/
    # digest/source paths), and a spoofed __class__=str reached
    # str.__len__. type() reads the real class, so a genuine str
    # subclass still passes and neither forgery is consulted.
    return issubclass(type(value), str)


def _label(value, field: str, *, identifier: bool = False) -> str:
    if not _is_str(value):
        raise TypeError(f"{field} must be a string")
    # Raw length before the plain copy (str.__len__ bypasses subclass
    # lies): a 5M-char label was duplicated whole before the cap saw it.
    if str.__len__(value) > _MAX_RAW_LABEL_CHARS:
        raise ValueError(f"{field} exceeds {_MAX_RAW_LABEL_CHARS} characters")
    plain = _plain_str(value)
    if len(plain) > _MAX_RAW_LABEL_CHARS:
        raise ValueError(f"{field} exceeds {_MAX_RAW_LABEL_CHARS} characters")
    cleaned = plain.strip()
    if not cleaned:
        raise ValueError(f"{field} is required")
    # Surrounding whitespace is normalised away, matching
    # core/provenance.py: the stored form is the canonical identity.
    if len(cleaned) > _MAX_LABEL_CHARS:
        raise ValueError(f"{field} exceeds {_MAX_LABEL_CHARS} characters")
    # Cc/Cf/Cs/Zl/Zp: bidi overrides, zero-width marks and line/paragraph
    # separators mint look-alike provenance (an "agent" that renders as
    # another agent), and lone surrogates cannot be encoded at all.
    # Cn (unassigned, incl. noncharacters) and Co (private use) plus blank
    # glyphs are invisible twins of the same kind.
    if any(
        unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp", "Cn", "Co"}
        or ch in _INVISIBLE_BLANKS
        or ch in _MC_VIRAMAS
        # Invisible Mn modifiers (Mongolian FVS and kin) render as
        # nothing: "velan"+U+180B minted a parallel agent/id here while
        # identity/provenance refuse it (probed 2026-12-16).
        or ch in FORMAT_MN_GLYPHS
        for ch in cleaned
    ):
        raise ValueError(f"{field} must not contain control characters")
    # A punctuation-only label ("...", "___", "—") attested a phantom
    # provenance id/agent/activity/source/episode: provenance must name
    # something visible, as chat_persistence._require_id already demands
    # of the same fields on its writer path. Only L/N/So count as that
    # base: every S category let a bare "$"/"€" (Sc), "+"/"|" (Sm) or
    # "^" (Sk) attest the same phantom; "$100"/"☀" stay legitimate.
    if not any(
        (cat := unicodedata.category(ch))[0] in "LN" or cat == "So"
        for ch in cleaned
    ):
        raise ValueError(f"{field} must contain a visible letter, digit or symbol")
    # NFKC-unstable spellings (fullwidth, NFD) render as the real label
    # but mint parallel provenance; refuse, never fold onto another
    # identity. Non-ASCII whitespace (NBSP and kin) is a twin separator.
    if unicodedata.normalize("NFKC", cleaned) != cleaned:
        raise ValueError(f"{field} must be NFKC-stable")
    if any(ch.isspace() and ch != " " for ch in cleaned):
        raise ValueError(f"{field} must not contain non-ASCII whitespace")
    # Dash/underscore/apostrophe and dot twins render as the honest
    # "-"/"_"/"'"/"." separator while minting parallel provenance beside
    # it: "owner"+U+2010+"agent" / "ep"+U+00B7+"1" were stored here while
    # core/provenance refuses them (probed 2026-12-16). Every label kind
    # is identity, so this is not identifier-only; honest ASCII
    # separators and native dot orthography (Catalan "l·l") stay legal.
    if any(ch in IDENTIFIER_SEPARATOR_LOOKALIKES for ch in cleaned) \
            or has_identifier_dot_lookalike(cleaned):
        raise ValueError(f"{field} must not contain separator look-alikes")
    if identifier:
        if any(ch.isspace() for ch in cleaned):
            raise ValueError(f"{field} must not contain whitespace")
        if any(ch in "/\\[]" or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
            # Box/colon separator twins (central registries): render as
            # "velan|x"/"velan:x" yet keyed a parallel id beside it.
            or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
            or ch in IDENTIFIER_COLON_LOOKALIKES
               for ch in cleaned):
            # Path/bracket characters forge locations and headers when an
            # id is rendered elsewhere; ":" stays (prov:kind:digest).
            raise ValueError(f"{field} must not contain path or bracket characters")
        if is_mixed_script_identifier(cleaned):
            raise ValueError(f"{field} must not mix confusable scripts")
    elif any(is_mixed_script_identifier(word) for word in cleaned.split(" ")):
        # Free labels (activity/agent) are identity fields too: a Greek
        # omicron in "owner" or a variation selector mints a parallel
        # agent. Per word, so a multi-word label whose words are each in
        # one alphabet stays legitimate.
        raise ValueError(f"{field} must not mix confusable scripts")
    return cleaned


# Visual-twin skeleton for source-id twin checks (same registries as
# Observer/access_gate/config): NFKC+casefold alone let "l1" beside
# "I1", "O0"/"00" and all-Cyrillic "асе" beside Latin "ace" count one
# source twice as independent evidence (probed 2026-12-16). Upper
# twins fold before casefold so В/B, Н/H, Т/T survive; same-script
# l/I/1 and O/0 fold too. S/5, Z/2, B/8 and multi-glyph rn/m, cl/d
# stay distinct. Stored ids verbatim; a single twin-shaped id alone
# stays valid.
_SOURCE_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_SOURCE_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_SOURCE_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _source_identity_key(value: str) -> str:
    return unicodedata.normalize("NFKC", value.translate(_SOURCE_SKELETON_UPPER)) \
        .translate(_SOURCE_SKELETON_UPPER).casefold() \
        .translate(_SOURCE_SKELETON).translate(_SOURCE_SAME_SCRIPT)


def _source_ids(value) -> list[str]:
    # A bare string would be stored as one property yet read back elsewhere
    # as an iterable of one-letter "sources"; a dict contributes only keys.
    if type(value) not in (list, tuple):
        # A list subclass can yield endlessly (duplicates never trip the
        # unique cap) or mutate mid-scan; only exact containers are read.
        raise TypeError("derived_source_ids must be a list of source id strings")
    if len(value) > _MAX_SOURCE_IDS * 4:
        # Bound the scan itself: a huge duplicate list must fail fast,
        # not be walked entry by entry before the unique cap trips.
        raise ValueError(f"more than {_MAX_SOURCE_IDS * 4} source ids scanned")
    cleaned_ids: list[str] = []
    seen: dict[str, str] = {}
    for scanned, item in enumerate(value):
        if scanned > _MAX_SOURCE_IDS * 4:
            raise ValueError(f"more than {_MAX_SOURCE_IDS * 4} source ids scanned")
        cleaned = _label(item, "derived_source_ids entry", identifier=True)
        # Case/NFKC/visual twins ("Source1"/"source1", "l1"/"I1",
        # "ace"/"асе") are one source counted twice as evidence;
        # exact duplicates dedupe, twin spellings are refused so the
        # caller canonicalises explicitly.
        fold = _source_identity_key(cleaned)
        previous = seen.get(fold)
        if previous is None:
            seen[fold] = cleaned
            cleaned_ids.append(cleaned)
            if len(cleaned_ids) > _MAX_SOURCE_IDS:
                raise ValueError(f"more than {_MAX_SOURCE_IDS} source ids")
        elif previous != cleaned:
            raise ValueError("derived_source_ids contains twin spellings of one source")
    if not cleaned_ids:
        raise ValueError("derived_source_ids must not be empty")
    return cleaned_ids


def _normalized_metadata(metadata: dict) -> dict:
    if type(metadata) is not dict:
        # A dict subclass can lie in get()/__bool__/__contains__ and attest
        # values it does not hold.
        raise TypeError("provenance metadata must be a dict")
    if len(metadata) > _MAX_METADATA_KEYS:
        raise ValueError("too many provenance metadata fields")
    # Exact plain-str keys only, read from the stored pairs: a str
    # subclass with forged __hash__/__eq__ equal to "provenance_agent"
    # shadowed the real key, so the attacker's value was persisted as
    # the agent while the caller's own entry was ignored.
    stored = {}
    for key, value in metadata.items():
        if type(key) is not str:
            raise TypeError("provenance metadata keys must be plain strings")
        stored[key] = value
    metadata = stored
    unknown = set(metadata) - PROVENANCE_FIELDS
    if unknown:
        # Never echo unknown keys: they can be 100k chars or carry newlines
        # into logs (log forging through the error message).
        raise ValueError(
            f"unsupported provenance metadata fields: {len(unknown)} unknown"
        )
    authoritative = metadata.get("authoritative_fact")
    if authoritative is not None and authoritative is not False:
        raise ValueError("derived provenance cannot mark an episode authoritative")
    if not (set(metadata) - {"authoritative_fact"}):
        # authoritative_fact=False alone is not provenance: writing only
        # it attested "updated" for an episode that gained no origin
        # record at all. The empty dict already means "unchanged".
        raise ValueError("provenance metadata carries no provenance field")

    normalized: dict = {}
    for field in ("provenance_id", "provenance_activity", "provenance_agent"):
        if field in metadata:
            normalized[field] = _label(metadata[field], field, identifier=(field == "provenance_id"))
    if "payload_sha256" in metadata:
        digest = metadata["payload_sha256"]
        if not _is_str(digest):
            raise TypeError("payload_sha256 must be a string")
        digest = _plain_str(digest)
        if len(digest) > 256:
            raise ValueError("payload_sha256 must be a sha256 hex digest")
        digest = digest.strip().lower()
        if not _DIGEST_RE.match(digest):
            raise ValueError("payload_sha256 must be a sha256 hex digest")
        normalized["payload_sha256"] = digest
    if "derived_source_ids" in metadata:
        normalized["derived_source_ids"] = _source_ids(metadata["derived_source_ids"])
    normalized["authoritative_fact"] = False
    return normalized


async def _execute(graphiti, query: str, **params):
    """One bounded driver query; failure attests nothing, leaks nothing.

    Raw driver errors can carry the bolt URI with credentials, and a hung
    (or cancellation-swallowing) driver hung provenance writes forever
    (probed 2026-12-16). bounded_await bounds even a swallowing driver;
    timeout/driver error is a clean RuntimeError, cancellation
    propagates. Result/records validation stays with the caller, so the
    honest LookupError/ValueError shapes below are unchanged.
    """
    try:
        return await bounded_await(
            graphiti.driver.execute_query(query, **params),
            timeout=QUERY_TIMEOUT_SECONDS)
    except asyncio.CancelledError:
        raise
    except BaseException:
        # bounded_await already converts BaseException raised *inside*
        # the awaitable, but evaluating graphiti.driver.execute_query(...)
        # is synchronous caller-side code: a hostile driver property or
        # execute_query raising KeyboardInterrupt/SystemExit/custom
        # BaseException escaped verbatim with its message (bolt URI
        # credentials) and could kill the process (probed 2026-12-17:
        # 4/4 sync shapes leaked). Same tradeoff as driver_bounds: an
        # untrusted driver must not own process death; genuine outer
        # cancellation still arrives as CancelledError at the await.
        raise RuntimeError("graph query failed") from None


def _records_of(result, what: str):
    # result.records is driver-controlled: a hostile property raising
    # BaseException (or a secret-carrying Exception) escaped verbatim
    # past every caller's except Exception (probed 2026-12-17). No await
    # point here, so even a forged CancelledError is just malformed
    # driver output, never outer cancellation.
    try:
        return getattr(result, "records", None)
    except BaseException:
        raise ValueError(
            f"driver returned malformed records for provenance {what}"
        ) from None


async def persist_provenance_metadata(
    graphiti,
    episode_uuid: str,
    metadata: dict,
    *,
    only_if_absent: str | None = None,
) -> dict:
    """Write validated provenance fields onto exactly one episode.

    ``only_if_absent`` names a provenance field that must still be unset for
    the write to happen (migration must never overwrite provenance that
    appeared after the plan was made). When the conditional write matches
    nothing, a follow-up read distinguishes a missing episode
    (``LookupError``) from one that already carries provenance
    (``{"status": "already_present", ...}``), instead of guessing.
    """
    uuid = _label(episode_uuid, "episode_uuid", identifier=True)
    if only_if_absent is not None:
        if type(only_if_absent) is not str or only_if_absent not in PROVENANCE_FIELDS:
            raise ValueError("only_if_absent must be a provenance field name")
        # Interpolate only the canonical literal, never the caller's object:
        # a str subclass __format__ could otherwise inject Cypher text.
        only_if_absent = next(f for f in PROVENANCE_FIELDS if f == only_if_absent)
    if type(metadata) is dict and not metadata:
        # "unchanged" is an attestation about a real episode: verify it
        # exists instead of certifying a missing uuid as untouched.
        probe = await _execute(graphiti,
            "MATCH (e:Episodic {uuid:$uuid}) RETURN e.uuid AS uuid",
            uuid=uuid,
        )
        probe_records = _records_of(probe, "probe")
        if type(probe_records) not in (list, tuple) or len(probe_records) > 1 or (
            probe_records
            and not (
                type(probe_records[0]) is dict
                and type(probe_records[0].get("uuid")) is str
                and probe_records[0]["uuid"] == uuid
            )
        ):
            raise ValueError("driver returned malformed records for provenance probe")
        if not probe_records:
            raise LookupError(f"episode not found for provenance update: {uuid}")
        return {"status": "unchanged", "episode_uuid": uuid}
    normalized = _normalized_metadata(metadata)

    params = {"uuid": uuid, **normalized}
    assignments = ", ".join(f"e.{key} = ${key}" for key in normalized)
    condition = f" WHERE e.{only_if_absent} IS NULL" if only_if_absent else ""
    result = await _execute(graphiti,
        f"MATCH (e:Episodic {{uuid:$uuid}}){condition} "
        f"SET {assignments} RETURN e.uuid AS uuid",
        **params,
    )
    records = _records_of(result, "update")
    if type(records) not in (list, tuple):
        # A truthy non-list (e.g. a string) must never attest "updated".
        raise ValueError("driver returned malformed records for provenance update")
    if records and not (
        len(records) == 1
        and type(records[0]) is dict
        and type(records[0].get("uuid")) is str
        and records[0]["uuid"] == uuid
    ):
        # A record for another episode (or several) must never attest that
        # this episode was updated.
        raise ValueError("driver returned malformed records for provenance update")
    if not records:
        if only_if_absent:
            probe = await _execute(graphiti,
                f"MATCH (e:Episodic {{uuid:$uuid}}) "
                f"RETURN e.{only_if_absent} AS existing",
                uuid=uuid,
            )
            probe_records = _records_of(probe, "probe")
            if type(probe_records) not in (list, tuple) or len(probe_records) > 1 or (
                probe_records and type(probe_records[0]) is not dict
            ):
                raise ValueError("driver returned malformed records for provenance probe")
            if probe_records:
                if probe_records[0].get("existing") is None:
                    # Conditional write matched nothing yet the field is
                    # still unset: inconsistent driver/race, never guess
                    # "already_present".
                    raise ValueError(
                        "driver returned inconsistent records for provenance probe"
                    )
                return {"status": "already_present", "episode_uuid": uuid}
        raise LookupError(f"episode not found for provenance update: {uuid}")
    return {"status": "updated", "episode_uuid": uuid}
