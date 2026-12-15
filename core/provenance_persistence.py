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

import re
import unicodedata

from core.text_utils import is_mixed_script_identifier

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


def _plain_str(value: str) -> str:
    # A str subclass can override strip/lower/__format__ and forge the
    # identity or digest it claims to carry (strip() -> "owner-agent",
    # lower() -> a valid digest, __format__ -> Cypher text). Rebuild a
    # plain str from the real stored characters, bypassing hooks.
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


def _label(value, field: str, *, identifier: bool = False) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    plain = _plain_str(value)
    if len(plain) > _MAX_RAW_LABEL_CHARS:
        raise ValueError(f"{field} exceeds {_MAX_RAW_LABEL_CHARS} characters")
    cleaned = plain.strip()
    if not cleaned:
        raise ValueError(f"{field} is required")
    if len(cleaned) > _MAX_LABEL_CHARS:
        raise ValueError(f"{field} exceeds {_MAX_LABEL_CHARS} characters")
    # Cc/Cf/Cs/Zl/Zp: bidi overrides, zero-width marks and line/paragraph
    # separators mint look-alike
    # provenance (an "agent" that renders as another agent), and lone
    # surrogates cannot be encoded at all. Free labels (activity/agent)
    # may still mix scripts and contain spaces; identifiers may not.
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for ch in cleaned):
        raise ValueError(f"{field} must not contain control characters")
    if identifier:
        if any(ch.isspace() for ch in cleaned):
            raise ValueError(f"{field} must not contain whitespace")
        if is_mixed_script_identifier(cleaned):
            raise ValueError(f"{field} must not mix Cyrillic and Latin letters")
    return cleaned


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
    seen: set[str] = set()
    for scanned, item in enumerate(value):
        if scanned > _MAX_SOURCE_IDS * 4:
            raise ValueError(f"more than {_MAX_SOURCE_IDS * 4} source ids scanned")
        cleaned = _label(item, "derived_source_ids entry", identifier=True)
        if cleaned not in seen:
            seen.add(cleaned)
            cleaned_ids.append(cleaned)
            if len(cleaned_ids) > _MAX_SOURCE_IDS:
                raise ValueError(f"more than {_MAX_SOURCE_IDS} source ids")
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

    normalized: dict = {}
    for field in ("provenance_id", "provenance_activity", "provenance_agent"):
        if field in metadata:
            normalized[field] = _label(metadata[field], field, identifier=(field == "provenance_id"))
    if "payload_sha256" in metadata:
        digest = metadata["payload_sha256"]
        if not isinstance(digest, str):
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
        return {"status": "unchanged", "episode_uuid": uuid}
    normalized = _normalized_metadata(metadata)

    params = {"uuid": uuid, **normalized}
    assignments = ", ".join(f"e.{key} = ${key}" for key in normalized)
    condition = f" WHERE e.{only_if_absent} IS NULL" if only_if_absent else ""
    result = await graphiti.driver.execute_query(
        f"MATCH (e:Episodic {{uuid:$uuid}}){condition} "
        f"SET {assignments} RETURN e.uuid AS uuid",
        **params,
    )
    records = getattr(result, "records", None)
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
            probe = await graphiti.driver.execute_query(
                f"MATCH (e:Episodic {{uuid:$uuid}}) "
                f"RETURN e.{only_if_absent} AS existing",
                uuid=uuid,
            )
            probe_records = getattr(probe, "records", None)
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
