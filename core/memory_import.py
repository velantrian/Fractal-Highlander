"""Preview-first external memory import.

Imported material is isolated in the `imports` namespace and treated as
untrusted input. Importing does not grant durable-promotion authority.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

# NOTE: knowledge.ingest is imported lazily in apply_import_plan. A top-level
# import made `import core.memory_import` crash in a fresh interpreter:
# knowledge/__init__ -> knowledge.retrieval -> core.memory_import (partially
# initialized, IMPORT_GROUP_ID not yet defined). Preview must not need ingest.
MAX_IMPORT_BYTES = 10 * 1024 * 1024
MAX_IMPORT_ENTRIES = 5000
# Raw extracted snippets before dedupe: a 10 MB file of 2M copies of "a"
# otherwise amplifies to ~90 MB RSS before the unique-entry cap can bite.
MAX_IMPORT_RAW_TEXTS = 100_000
MAX_IMPORT_DEPTH = 64
MAX_IMPORT_WARNINGS = 100
MAX_IMPORT_WARNING_CHARS = 1000
MAX_IMPORT_COUNT = 1_000_000
IMPORT_GROUP_ID = "imports"
_SOURCE_TYPE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
ingest_text_document = None  # resolved lazily in apply_import_plan (see above)


def _read_bounded(path: Path) -> str:
    # Bounded read, not stat-then-read: a file swapped/grown between the
    # size check and the read (TOCTOU) must not blow past the cap.
    with path.open("rb") as fh:
        raw = fh.read(MAX_IMPORT_BYTES + 1)
    if len(raw) > MAX_IMPORT_BYTES:
        raise ValueError(f"import file exceeds {MAX_IMPORT_BYTES} bytes")
    # utf-8-sig: a BOM from a Windows export is framing, not content;
    # without this a legitimate .json export failed as "invalid JSON".
    return raw.decode("utf-8-sig")


def _reject_constant(name: str):
    # json.loads otherwise accepts NaN/Infinity literals that are not JSON.
    raise ValueError(f"invalid JSON constant: {name}")


def _no_duplicate_keys(pairs):
    # Duplicate keys are ambiguous: json.loads silently keeps the last,
    # so an earlier "content" would vanish without any trace in preview.
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key in import: {key[:64]!r}")
        obj[key] = value
    return obj


def _loads(text: str):
    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
    except RecursionError as exc:
        raise ValueError("import JSON nested too deeply") from exc


def _extract_json_text(value: Any, _depth: int = 0, _out: list[str] | None = None) -> list[str]:
    """Extract human-readable text conservatively from common export shapes."""
    if _depth > MAX_IMPORT_DEPTH:
        raise ValueError("import JSON nested too deeply")
    texts: list[str] = [] if _out is None else _out
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned:
            # A lone surrogate (JSON "\ud800") cannot be encoded or stored;
            # refuse cleanly here instead of crashing later on .encode().
            try:
                cleaned.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError("import text contains unpaired surrogates") from exc
            texts.append(cleaned)
            if len(texts) > MAX_IMPORT_RAW_TEXTS:
                raise ValueError(
                    f"import contains more than {MAX_IMPORT_RAW_TEXTS} raw entries; refusing"
                )
    elif isinstance(value, list):
        for item in value:
            _extract_json_text(item, _depth + 1, texts)
    elif isinstance(value, dict):
        # Prefer common content-bearing fields before recursively inspecting values.
        preferred = ["content", "text", "message", "prompt", "response", "summary"]
        matched = False
        for key in preferred:
            if key in value:
                matched = True
                _extract_json_text(value[key], _depth + 1, texts)
        if not matched:
            for item in value.values():
                _extract_json_text(item, _depth + 1, texts)
    return texts


def build_import_plan(path: str, *, source_type: str = "auto") -> dict:
    """Parse one export into a bounded, side-effect-free import plan."""
    if not isinstance(path, (str, Path)):
        raise ValueError("import path must be a string path")
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise FileNotFoundError(target)

    if not isinstance(source_type, str) or not _SOURCE_TYPE.match(source_type):
        raise ValueError("source_type must be a short identifier")
    raw = _read_bounded(target)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    suffix = target.suffix.lower()
    detected = source_type if source_type != "auto" else suffix.lstrip(".") or "text"
    if not _SOURCE_TYPE.match(detected):
        detected = "text"

    if suffix == ".json":
        try:
            texts = _extract_json_text(_loads(raw))
        except json.JSONDecodeError as exc:
            raise ValueError("invalid JSON import") from exc
    elif suffix == ".jsonl":
        texts = []
        for line_number, line in enumerate(raw.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                _extract_json_text(_loads(line), _out=texts)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at line {line_number}") from exc
    else:
        texts = [raw.strip()] if raw.strip() else []

    # Preserve order while removing exact duplicate snippets from the plan.
    deduped: list[str] = []
    seen: set[str] = set()
    for text in texts:
        cleaned = text.strip()
        if not cleaned:
            continue
        key = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cleaned)
        if len(deduped) > MAX_IMPORT_ENTRIES:
            raise ValueError(f"import contains more than {MAX_IMPORT_ENTRIES} unique entries; refusing partial import")

    return {
        "mode": "PREVIEW",
        "source_path": str(target),
        "source_type": detected,
        "source_sha256": digest,
        "origin_class": "untrusted",
        "target_group_id": IMPORT_GROUP_ID,
        "entry_count": len(deduped),
        "entries": [
            {
                "index": index,
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "chars": len(text),
                "preview": text[:240],
            }
            for index, text in enumerate(deduped, start=1)
        ],
        "_payload": deduped,
        "writes_performed": False,
    }


def _count(value: Any) -> int:
    # A forged/buggy ingest summary must not attest 10**30 added entries.
    if isinstance(value, int) and not isinstance(value, bool) and 0 < value <= MAX_IMPORT_COUNT:
        return value
    return 0


async def apply_import_plan(memory, plan: dict, *, apply: bool = False) -> dict:
    """Apply a previously built plan only when explicitly requested.

    The payload must match the previewed entries hash-for-hash: what was
    previewed is what may be written, nothing injected or replaced after.
    """
    if not isinstance(plan, dict):
        raise ValueError("import plan must be a dict")
    # Exactly True writes. Truthiness made apply="false" perform the import.
    if not isinstance(apply, bool):
        raise ValueError("apply must be True or False")
    public_plan = {key: value for key, value in plan.items() if key != "_payload"}
    if not apply:
        return public_plan
    if plan.get("origin_class") != "untrusted":
        raise ValueError("external imports must enter as origin_class=untrusted")
    if plan.get("target_group_id") != IMPORT_GROUP_ID:
        raise ValueError("external imports must enter the isolated imports namespace")
    payload = plan.get("_payload")
    entries = plan.get("entries")
    entry_count = plan.get("entry_count")
    if not isinstance(payload, list) or not isinstance(entries, list) \
            or len(payload) != len(entries) \
            or not isinstance(entry_count, int) or isinstance(entry_count, bool) \
            or entry_count != len(payload) \
            or len(payload) > MAX_IMPORT_ENTRIES:
        raise ValueError("import payload does not match the previewed plan")
    seen_digests: set[str] = set()
    for position, (text, entry) in enumerate(zip(payload, entries), start=1):
        if not isinstance(text, str) or not isinstance(entry, dict):
            raise ValueError("import payload does not match the previewed plan")
        try:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        except UnicodeEncodeError as exc:
            raise ValueError("import payload does not match the previewed plan") from exc
        # The whole previewed entry must describe this text: a forged
        # preview/index/chars would otherwise be attested in APPLIED.
        # Duplicate payload texts bypass build-time dedupe, so refuse them.
        if entry.get("sha256") != digest or digest in seen_digests \
                or entry.get("index") != position \
                or entry.get("chars") != len(text) \
                or entry.get("preview") != text[:240]:
            raise ValueError("import payload does not match the previewed plan")
        seen_digests.add(digest)
    source_type = plan.get("source_type", "unknown")
    if not isinstance(source_type, str) or not _SOURCE_TYPE.match(source_type):
        source_type = "unknown"
    source_sha = plan.get("source_sha256", "")
    if not isinstance(source_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha):
        source_sha = ""

    ingest = ingest_text_document
    if ingest is None:
        from knowledge.ingest import ingest_text_document as ingest

    added = 0
    skipped = 0
    warnings: list[str] = []
    warnings_dropped = 0
    source = f"external_import:{source_type}:{source_sha[:16]}"
    for text in payload:
        # Bypass the owner-default convenience wrapper so import provenance is
        # classified before Graphiti entity finalization, not repaired afterwards.
        result = await ingest(
            memory.graphiti,
            text,
            source_description=source,
            user_id=memory.user_id,
            group_id=IMPORT_GROUP_ID,
            origin_class="untrusted",
        )
        if not isinstance(result, dict):
            warnings.append("ingest returned no summary for one entry")
            continue
        added += _count(result.get("added"))
        skipped += _count(result.get("skipped"))
        raw_warnings = result.get("warnings")
        if isinstance(raw_warnings, list):
            # Bounded: one buggy ingest summary returned 5000 x 100k-char
            # warnings (500M chars) straight into the APPLIED report.
            for warning in raw_warnings:
                if not isinstance(warning, str):
                    continue
                if len(warnings) >= MAX_IMPORT_WARNINGS:
                    warnings_dropped += 1
                    continue
                warnings.append(warning[:MAX_IMPORT_WARNING_CHARS])
    if warnings_dropped:
        warnings.append(f"{warnings_dropped} further ingest warnings omitted")

    return {
        **public_plan,
        "mode": "APPLIED",
        "added": added,
        "skipped": skipped,
        "warnings": warnings,
        "writes_performed": True,
        "promotion_authorized": False,
    }
