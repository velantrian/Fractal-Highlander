"""Fail-closed provenance migration planning for legacy derived episodes.

A plan is only READY when its sources are real: a stored string or dict in
the source field is corrupt lineage, not a list of one-letter sources, and
non-string entries are never coerced into ids that never existed. Applying
a plan re-derives the provenance id from its kind, sources, activity, agent
and payload digest, so a hand-assembled "READY" plan cannot stamp forged
provenance onto an episode, and the write itself is conditional on the
episode still having no provenance.
"""

from __future__ import annotations

import unicodedata

from core.provenance import build_provenance_record, provenance_id
from core.provenance_persistence import persist_provenance_metadata
from core.text_utils import is_mixed_script_identifier

# A scan that silently truncates would report a partial migration as the
# whole picture; exceeding the bound fails closed instead.
MAX_SCAN_RECORDS = 100_000
MAX_SOURCE_IDS_SCANNED = 400_000
# Raw caps are checked before strip/hash so a megabyte padding shell is
# refused without scanning it; content over the cap blocks the plan
# instead of being silently truncated into a digest of something else.
MAX_RAW_LABEL_CHARS = 4_096
MAX_CONTENT_CHARS = 1_000_000

# kind -> (source field in the legacy record, activity, agent)
_KINDS = {
    "chat_summary": ("summarized_turns", "chat_summary_synthesis", "fractal:summary"),
    "l3_profile": ("derived_source_ids", "l3_semantic_synthesis", "fractal:l3"),
}


def _clean_label(value, *, identifier: bool = False) -> str | None:
    # Exact plain str only: a subclass lying in strip() used to forge a
    # clean uuid/kind/existing-provenance out of corrupt stored text and
    # mint READY / ALREADY_MIGRATED verdicts that never existed.
    if type(value) is not str or len(value) > MAX_RAW_LABEL_CHARS:
        return None
    cleaned = str.strip(value)
    if not cleaned or len(cleaned) > 512:
        return None
    # Cc/Cf/Cs, matching the persistence layer: a bidi/zero-width uuid
    # planned READY here used to crash at apply time, and bidi existing
    # provenance was falsely reported ALREADY_MIGRATED.
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Cs"} for ch in cleaned):
        return None
    if identifier:
        if any(ch.isspace() for ch in cleaned):
            return None
        # A decomposed/compatibility form is a twin of its NFKC form;
        # canonicalising would point the plan at a different stored key
        # than the one scanned, so non-stable identifiers fail closed.
        if unicodedata.normalize("NFKC", cleaned) != cleaned:
            return None
        if is_mixed_script_identifier(cleaned):
            return None
    return cleaned


def _plan(uuid: str, kind: str, status: str, **extra) -> dict:
    return {"uuid": uuid, "kind": kind, "status": status,
            "writes_performed": False, **extra}


def _source_ids(raw) -> tuple[list[str] | None, str | None]:
    """Return (ids, error_status). Missing and corrupt stay distinct."""
    if raw is None:
        return None, "BLOCKED_MISSING_SOURCE_IDS"
    if type(raw) not in (list, tuple):
        # A string/dict here is corrupt lineage; iterating it would invent
        # per-character or key-only "sources" and mark the plan READY. A
        # list subclass lying in __iter__/__len__ invents sources the same
        # way, so only exact containers read through the base class pass.
        return None, "BLOCKED_INVALID_SOURCE_IDS"
    if len(raw) > MAX_SOURCE_IDS_SCANNED:
        return None, "BLOCKED_INVALID_SOURCE_IDS"
    ids: list[str] = []
    seen: set[str] = set()
    iterator = list.__iter__(raw) if type(raw) is list else tuple.__iter__(raw)
    for value in iterator:
        if type(value) is not str or len(value) > MAX_RAW_LABEL_CHARS:
            return None, "BLOCKED_INVALID_SOURCE_IDS"
        cleaned = str.strip(value)
        if not cleaned:
            continue
        if _clean_label(cleaned, identifier=True) is None:
            return None, "BLOCKED_INVALID_SOURCE_IDS"
        if cleaned not in seen:
            seen.add(cleaned)
            ids.append(cleaned)
    if not ids:
        return None, "BLOCKED_MISSING_SOURCE_IDS"
    return ids, None


def plan_legacy_artifact(record: dict) -> dict:
    # Exact dict read via the base class: a dict subclass lying in get()
    # forged a whole clean record (uuid/kind/sources) over corrupt data.
    if type(record) is not dict:
        raise TypeError("legacy artifact record must be a dict")
    raw_uuid = dict.get(record, "uuid")
    raw_kind = dict.get(record, "episode_kind")
    uuid = _clean_label(raw_uuid, identifier=True) or ""
    kind = _clean_label(raw_kind) or ""

    existing = dict.get(record, "provenance_id")
    if existing is not None:
        if _clean_label(existing, identifier=True) is not None:
            return _plan(uuid, kind, "ALREADY_MIGRATED")
        # Present but unreadable provenance: neither claim it migrated nor
        # overwrite it with a fresh derivation.
        return _plan(uuid, kind, "BLOCKED_INVALID_PROVENANCE")
    if not uuid:
        # Present but unreadable (subclass, padding shell, corrupt text)
        # is INVALID, not MISSING: the two need different operator action.
        if isinstance(raw_uuid, str) and not (
            type(raw_uuid) is str
            and len(raw_uuid) <= MAX_RAW_LABEL_CHARS
            and not str.strip(raw_uuid)
        ):
            return _plan(uuid, kind, "BLOCKED_INVALID_UUID")
        return _plan(uuid, kind, "BLOCKED_MISSING_UUID")
    if kind not in _KINDS:
        return _plan(uuid, kind, "OUT_OF_SCOPE")

    content = dict.get(record, "content")
    if content is None:
        content = ""
    if type(content) is not str or len(content) > MAX_CONTENT_CHARS:
        return _plan(uuid, kind, "BLOCKED_INVALID_RECORD")

    source_field, activity, agent = _KINDS[kind]
    source_ids, error = _source_ids(dict.get(record, source_field))
    if error:
        return _plan(uuid, kind, error)
    try:
        provenance = build_provenance_record(
            kind=kind, source_ids=source_ids,
            activity=activity, agent=agent, payload=content,
        )
    except (TypeError, ValueError):
        return _plan(uuid, kind, "BLOCKED_INVALID_SOURCE_IDS")
    return _plan(uuid, kind, "READY", source_ids=source_ids, provenance=provenance)


async def scan_legacy_derived(graphiti) -> list[dict]:
    result = await graphiti.driver.execute_query(
        """
        MATCH (e:Episodic)
        WHERE e.episode_kind IN ['chat_summary','l3_profile']
        RETURN e.uuid AS uuid,
               e.episode_kind AS episode_kind,
               coalesce(e.content,e.episode_body,'') AS content,
               e.summarized_turns AS summarized_turns,
               e.derived_source_ids AS derived_source_ids,
               e.provenance_id AS provenance_id
        ORDER BY coalesce(e.created_at,e.valid_at) ASC
        """
    )
    records = getattr(result, "records", None)
    if type(records) not in (list, tuple):
        raise ValueError("driver returned malformed records for provenance scan")
    if len(records) > MAX_SCAN_RECORDS:
        raise ValueError(
            f"provenance scan exceeds {MAX_SCAN_RECORDS} records; refusing partial plan"
        )
    plans = []
    iterator = list.__iter__(records) if type(records) is list else tuple.__iter__(records)
    for record in iterator:
        try:
            plans.append(plan_legacy_artifact(dict(record)))
        except (TypeError, ValueError):
            # One corrupt row must not kill the whole scan, and must not
            # vanish silently either: it stays visible as blocked.
            plans.append(_plan("", "", "BLOCKED_INVALID_RECORD"))
    return plans


async def apply_ready_plan(graphiti, plan: dict) -> dict:
    # Exact plain dicts read via the base class throughout: a provenance
    # dict subclass lying in get() passed every check with the real
    # derivation while __getitem__ handed persist a zeroed payload
    # digest, stamping an inconsistent attestation as APPLIED.
    if type(plan) is not dict or dict.get(plan, "status") != "READY" \
            or type(dict.get(plan, "status")) is not str:
        raise ValueError("only READY provenance migration plans may be applied")
    if dict.get(plan, "writes_performed") is not False:
        raise ValueError("READY plan must not already claim writes performed")
    kind = _clean_label(dict.get(plan, "kind"))
    if kind not in _KINDS:
        raise ValueError("READY plan kind is out of scope")
    _, activity, agent = _KINDS[kind]
    uuid = _clean_label(dict.get(plan, "uuid"), identifier=True)
    if uuid is None:
        raise ValueError("READY plan uuid is required")
    source_ids, error = _source_ids(dict.get(plan, "source_ids"))
    if error or source_ids is None:
        raise ValueError("READY plan source_ids are missing or invalid")

    provenance = dict.get(plan, "provenance")
    if type(provenance) is not dict:
        raise ValueError("READY plan provenance is required")
    if dict.get(provenance, "activity") != activity \
            or dict.get(provenance, "agent") != agent:
        raise ValueError("READY plan provenance activity/agent do not match its kind")
    if dict.get(provenance, "authoritative_fact") is not False:
        raise ValueError("READY plan provenance must not be authoritative")
    recorded_sources, recorded_error = _source_ids(dict.get(provenance, "source_ids"))
    if recorded_error or set(recorded_sources or []) != set(source_ids):
        raise ValueError("READY plan provenance sources do not match plan sources")
    payload_digest = _clean_label(dict.get(provenance, "payload_sha256"))
    if payload_digest is not None:
        payload_digest = str.lower(payload_digest)
    if payload_digest is None:
        raise ValueError("READY plan provenance payload_sha256 is required")
    # Re-derive the id: a forged or edited plan fails here instead of
    # stamping provenance that no derivation ever produced.
    try:
        expected_id = provenance_id(
            kind=kind, source_ids=source_ids, activity=activity, agent=agent,
            payload_digest=payload_digest,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"READY plan provenance is invalid: {exc}") from exc
    recorded_id = dict.get(provenance, "provenance_id")
    if type(recorded_id) is not str or recorded_id != expected_id:
        raise ValueError("READY plan provenance_id does not match its derivation")

    outcome = await persist_provenance_metadata(graphiti, uuid, {
        "provenance_id": expected_id,
        "provenance_activity": activity,
        "provenance_agent": agent,
        "payload_sha256": payload_digest,
        "derived_source_ids": source_ids,
        "authoritative_fact": False,
    }, only_if_absent="provenance_id")
    outcome_status = dict.get(outcome, "status") if type(outcome) is dict else None
    if type(outcome_status) is not str or outcome_status not in {
        "updated", "already_present",
    }:
        raise ValueError("provenance write returned an unknown outcome; not claiming applied")
    plain_provenance = {
        "provenance_id": expected_id,
        "kind": kind,
        "source_ids": list(source_ids),
        "activity": activity,
        "agent": agent,
        "payload_sha256": payload_digest,
        "authoritative_fact": False,
    }
    if outcome_status == "already_present":
        # Provenance appeared between scan and apply; keep the existing
        # record and say so, rather than overwriting or claiming success.
        return _plan(uuid, kind, "ALREADY_MIGRATED",
                     source_ids=list(source_ids), provenance=plain_provenance)
    return {**_plan(uuid, kind, "APPLIED", source_ids=list(source_ids),
                    provenance=plain_provenance), "writes_performed": True}
