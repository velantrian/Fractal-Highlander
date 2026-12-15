"""Deterministic provenance identities for derived Fractal artifacts.

The identity must distinguish *who* derived an artifact, not only from what:
two agents synthesising the same payload from the same sources are two
provenance facts, so ``build_provenance_record`` folds the agent into the id.
Direct ``provenance_id`` calls without an agent keep the legacy canonical
form (and therefore legacy ids) unchanged.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Iterable

from core.text_utils import is_mixed_script_identifier

_KIND_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_DIGEST_RE = re.compile(r"[0-9a-f]{64}\Z")
MAX_SOURCE_IDS = 100_000
MAX_SOURCE_ID_CHARS = 512
MAX_LABEL_CHARS = 128
# Bound the scan itself, not only the unique count: an endless stream of
# duplicates must fail closed instead of hanging the caller forever.
MAX_SOURCE_IDS_SCANNED = 400_000


def _has_invisible(text: str) -> bool:
    # Cc/Cf/Cs: bidi overrides and zero-width marks mint look-alike
    # provenance (an agent/source rendering as another), and lone
    # surrogates cannot be UTF-8 encoded into the canonical form at all.
    return any(unicodedata.category(ch) in {"Cc", "Cf", "Cs"} for ch in text)


def _label(value: str, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field} is required")
    if len(cleaned) > MAX_LABEL_CHARS:
        raise ValueError(f"{field} exceeds {MAX_LABEL_CHARS} characters")
    if _has_invisible(cleaned):
        raise ValueError(f"{field} must not contain control or format characters")
    return cleaned


def _kind(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("kind must be a string")
    cleaned = value.strip().lower()
    if not _KIND_RE.match(cleaned):
        raise ValueError("kind must be 1-64 chars of [a-z0-9_-] starting alphanumeric")
    return cleaned


def _sources(source_ids: Iterable[str]) -> list[str]:
    # A bare string is one id mistakenly passed as an iterable of characters;
    # a dict would silently contribute only its keys. Both are caller bugs,
    # and provenance built on them would attest to sources that never existed.
    if isinstance(source_ids, (str, bytes, dict)) or source_ids is None:
        raise TypeError("source_ids must be an iterable of source id strings")
    try:
        iterator = iter(source_ids)
    except TypeError:
        raise TypeError("source_ids must be an iterable of source id strings") from None
    sources = set()
    scanned = 0
    for value in iterator:
        scanned += 1
        if scanned > MAX_SOURCE_IDS_SCANNED:
            raise ValueError(f"more than {MAX_SOURCE_IDS_SCANNED} source ids scanned")
        if not isinstance(value, str):
            raise TypeError("every source id must be a string")
        cleaned = value.strip()
        if not cleaned:
            continue
        if len(cleaned) > MAX_SOURCE_ID_CHARS:
            raise ValueError(f"source id exceeds {MAX_SOURCE_ID_CHARS} characters")
        if _has_invisible(cleaned):
            raise ValueError("source id must not contain control or format characters")
        # Source ids are identifiers: the persistence layer refuses
        # whitespace and Cyrillic/Latin mixes, so accepting them here
        # would mint provenance that can never be stored honestly.
        if any(ch.isspace() for ch in cleaned):
            raise ValueError("source id must not contain whitespace")
        if is_mixed_script_identifier(cleaned):
            raise ValueError("source id must not mix Cyrillic and Latin letters")
        sources.add(cleaned)
        if len(sources) > MAX_SOURCE_IDS:
            raise ValueError(f"more than {MAX_SOURCE_IDS} source ids")
    if not sources:
        raise ValueError("at least one source id is required")
    return sorted(sources)


def provenance_id(
    *,
    kind: str,
    source_ids: Iterable[str],
    activity: str,
    payload_digest: str = "",
    agent: str = "",
) -> str:
    kind_clean = _kind(kind)
    if not isinstance(payload_digest, str):
        raise TypeError("payload_digest must be a string")
    digest_clean = payload_digest.strip().lower()
    if digest_clean and not _DIGEST_RE.match(digest_clean):
        raise ValueError("payload_digest must be empty or a sha256 hex digest")
    canonical_obj = {
        "kind": kind_clean,
        "activity": _label(activity, "activity"),
        "source_ids": _sources(source_ids),
        "payload_digest": digest_clean,
    }
    if agent:
        # Only present when known, so agent-less legacy ids stay stable.
        canonical_obj["agent"] = _label(agent, "agent")
    canonical = json.dumps(
        canonical_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"prov:{kind_clean}:{digest}"


def text_digest(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("text is not encodable as UTF-8 (lone surrogate?)") from exc
    return hashlib.sha256(encoded).hexdigest()


def build_provenance_record(
    *,
    kind: str,
    source_ids: Iterable[str],
    activity: str,
    agent: str,
    payload: str | None = None,
) -> dict:
    source_list = _sources(source_ids)
    agent_clean = _label(agent, "agent")
    # payload=None means "no payload attested"; payload="" is a real empty
    # payload and gets its own digest instead of colliding with "absent".
    payload_sha256 = text_digest(payload) if payload is not None else None
    pid = provenance_id(
        kind=kind,
        source_ids=source_list,
        activity=activity,
        payload_digest=payload_sha256 or "",
        agent=agent_clean,
    )
    return {
        "provenance_id": pid,
        "kind": _kind(kind),
        "source_ids": source_list,
        "activity": _label(activity, "activity"),
        "agent": agent_clean,
        "payload_sha256": payload_sha256,
        "authoritative_fact": False,
    }
