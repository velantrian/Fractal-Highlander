from __future__ import annotations

from datetime import datetime, timezone
from itertools import islice
from hashlib import sha256
import json
import math
import unicodedata
from uuid import NAMESPACE_URL, uuid4, uuid5
from zoneinfo import ZoneInfo

from core.config import get_config
from core.driver_bounds import bounded_await
from core.text_utils import (
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    is_mixed_script_identifier,
    MC_VIRAMA_GLYPHS,
    safe_type_name,
)
from .models import (
    ExperienceIngestRequest,
    ExperienceProvenance,
    ToolCallProvenance,
    _tag_identity_key,
)
from .redaction import redact_text, redact_value


EXPERIENCE_PROVENANCE_VERSION = "experience-provenance-v0"
TOOL_PROVENANCE_VERSION = "tool-provenance-v0"

# Persisted-child caps. Anything past a cap is omitted BEFORE hashing,
# provenance building or graph writes, and the omission is reported in the
# result ("truncated") instead of being silently dropped after the fact.
MAX_AFFECTED_FILES = 50
MAX_TOOL_CALLS = 100
MAX_TEST_RUNS = 50
MAX_ERRORS = 50
MAX_STACK_ENTRIES = 256
MAX_ARGS_JSON_CHARS = 65_536


# Writer-side re-validation bounds. The pydantic models enforce these on
# the normal path, but a model_construct/hostile caller bypasses them, and
# the writer is the last boundary before durable graph writes (the same
# reason child numbers are re-checked below). Values outside the model
# contract fail closed here instead of being stored verbatim.
_MAX_RAW_TEXT = 262_144
_MAX_CHILD_SCAN = 10_000
_STATUSES = ("success", "failure", "partial", "timeout", "aborted")
_PROVENANCE_STATES = ("unknown", "partial", "complete")
_INVISIBLE_CATEGORIES = ("Cc", "Cf", "Cs", "Zl", "Zp", "Cn", "Co")
# Blank glyphs render as nothing but are not Cf (braille blank, Hangul
# fillers, object replacement): same set the models refuse, re-checked
# here because model_construct bypasses them and the writer is the last
# boundary before durable graph writes.
# Egyptian full/half blank (U+13441/U+13442, Lo) and musical null
# notehead (U+1D159, So) included: a blank alone attested a project and
# "shell"+blank hashed as a parallel context in _norm.
_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so the Cc/Cf
# refusal missed them; twins were refused only incidentally by the
# mixed-script check, which is a heuristic, not this guarantee.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc viramas render as nothing after a base letter: "proj" + U+A9C0
# minted an invisible twin Project/Repo/File past the blank-glyph
# refusal (same nine the models refuse; visible Mc vowel signs such
# as Devanagari stay legitimate). The writer lagged the models here,
# so model_construct bypassed the refusal entirely.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils
_DRIVER_TIMEOUT_S = 180.0


def _real_isinstance(value, types) -> bool:
    # isinstance() consults a hostile __class__ property, which can
    # raise BaseException+secret verbatim (probe 2026-12-17: 39/52
    # leaked through every raw site in this module) or spoof a type
    # it does not store. Classify by real type only; honest
    # subclasses still pass and are read through the base class.
    return issubclass(type(value), types)


def _safe_str(value) -> str:
    # str() on a hostile object runs its __str__/__repr__, which can
    # raise BaseException+secret into hash/stack material.
    if _real_isinstance(value, str):
        return str.__getitem__(value, slice(None))
    try:
        return str(value)
    except BaseException:
        return ""

def _has_visible_base(value: str) -> bool:
    # Letter/digit/other-symbol only: "..."/"$" attested a phantom
    # project/repo/tag no reader can name (same rule as the models).
    return any(
        ch not in _BLANK_GLYPHS
        and (
            unicodedata.category(ch)[0] in "LN"
            or unicodedata.category(ch) == "So"
        )
        for ch in value
    )


def _plain_str(value, field: str, max_raw: int = _MAX_RAW_TEXT) -> str:
    """Rebuild a plain str without subclass hooks, bounded before copying."""
    if not _real_isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if str.__len__(value) > max_raw:
        raise ValueError(f"{field} is too long")
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


def _checked_choice(value, allowed: tuple[str, ...], field: str) -> str:
    plain = _plain_str(value, field, max_raw=64)
    if plain not in allowed:
        raise ValueError(f"{field} must be one of {allowed}")
    return plain


def _refuse_invisible(value: str, field: str, *, identifier: bool = False) -> str:
    previous = ""
    for ch in value:
        category = unicodedata.category(ch)
        if (
            category in _INVISIBLE_CATEGORIES or category == "Me"
            or ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS or ch in _FORMAT_MN
            # Variation selector after a letter/digit is an invisible
            # twin suffix; after a symbol it is emoji presentation.
            or (
                ("\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef")
                and previous
                and unicodedata.category(previous)[0] in "LN"
            )
        ):
            raise ValueError(f"{field} must not contain control or invisible characters")
        if identifier and category == "Zs" and ch != " ":
            raise ValueError(f"{field} must not contain control or invisible characters")
        previous = ch
    # L/N/So only: bare "$"/"€"/"+" (Sc/Sm) attested a phantom
    # run/tool identity no reader can name ("$100"/"☀" kept).
    if identifier and value and not _has_visible_base(value):
        raise ValueError(f"{field} must contain a visible character")
    return value


def _snapshot_list(values, field: str, max_scan: int = _MAX_CHILD_SCAN) -> list:
    """Snapshot a list/tuple by index; lying __len__/__iter__ cannot hang
    the writer or falsify truncated accounting."""
    if values is None:
        return []
    if _real_isinstance(values, list):
        count = list.__len__(values)
        if count > max_scan:
            raise ValueError(f"{field} has too many items")
        return [list.__getitem__(values, i) for i in range(count)]
    if _real_isinstance(values, tuple):
        count = tuple.__len__(values)
        if count > max_scan:
            raise ValueError(f"{field} has too many items")
        return [tuple.__getitem__(values, i) for i in range(count)]
    raise TypeError(f"{field} must be a list")


def _norm(value: str) -> str:
    # NFC first: an NFD spelling is the same context/tool as its NFC twin,
    # not a parallel partition. Invisible/blank glyphs are dropped so a
    # twin hashes as the honest spelling instead of minting a new context.
    # __bool__-lying str subclass must not hash as the empty context.
    text = unicodedata.normalize("NFC", value if _real_isinstance(value, str) else "")
    text = "".join(
        ch for ch in text
        if unicodedata.category(ch) not in _INVISIBLE_CATEGORIES
        and unicodedata.category(ch) != "Me"
        and ch not in _BLANK_GLYPHS
        and ch not in _MC_VIRAMAS
        and ch not in _FORMAT_MN
        and not ("\ufe00" <= ch <= "\ufe0f"
                 or "\U000e0100" <= ch <= "\U000e01ef")
    )
    return " ".join(text.strip().lower().split())


def _truncate(text: str | None, limit: int = 4000) -> str | None:
    if text is None:
        return None
    # Plain rebuild: __bool__/strip hooks must not erase stored text.
    cleaned = _plain_str(text, "text").strip()
    if not cleaned:
        return None
    return cleaned if len(cleaned) <= limit else cleaned[:limit] + "..."


def _safe_text(text: str | None, limit: int) -> str | None:
    if text is None:
        return None
    # Plain rebuild first: a str subclass must not steer strip/len/slice,
    # and a megabyte shell must not reach the redaction regexes.
    return _truncate(redact_text(_plain_str(text, "text")), limit)


def _clean_optional(
    value: str | None, limit: int = 512, *, identifier: bool = False
) -> str | None:
    """Redact + bound a scalar identity field before persistence or hashing.

    Goal/project/repo/tool names used to be stored verbatim, so a secret
    embedded in any of them (``API_KEY=...`` in a goal, a tokenised repo
    URL) landed in the graph in plaintext.
    """
    cleaned = _safe_text(value, limit)
    if cleaned is None:
        return None
    # Identity-shaped fields (project/repo/tool/trace/provider/...):
    # NFC so NFD is the same node, invisible/blank refused so a twin
    # cannot MERGE beside the honest spelling (models refuse these;
    # model_construct bypasses them).
    cleaned = _refuse_invisible(
        unicodedata.normalize("NFC", cleaned), "identity field"
    )
    # Non-blank but no visible base ("...", "$", combining-only)
    # attests a phantom identity the reader cannot inspect.
    if not _has_visible_base(cleaned):
        raise ValueError("identity field must contain a visible character")
    # Identifier fields (tool/branch/commit/framework/trace/provenance
    # ids) mirror the models' _clean_identifier: a Cyrillic look-alike
    # inside "shеll" minted a parallel tool/branch twin beside the
    # honest spelling under model_construct. Human-readable names
    # (project/repo) stay free, as in the models.
    if identifier and is_mixed_script_identifier(cleaned):
        raise ValueError("identity field must not mix confusable scripts")
    # Separator twins (central registry), identifier fields only:
    # "velan\u2034x" beside honest "velan'''x" persisted as a parallel
    # tool/trace identity under model_construct while every
    # registry-consuming guard refuses it (probed 2026-12-16).
    # Human-readable names (project/repo) keep typographic text.
    if identifier and any(
            ch in IDENTIFIER_SEPARATOR_LOOKALIKES for ch in cleaned):
        raise ValueError(
            "identity field must not contain separator look-alikes")
    return cleaned


def _canonical_string_list(values) -> list[str]:
    # Bounded snapshot: list(values) on a hostile/endless iterable hung
    # the envelope builder, and str(value) coerced arbitrary objects
    # through their __str__ into persisted tags.
    cleaned = set()
    seen_keys: dict[str, str] = {}
    for value in _snapshot_list(values, "tags", max_scan=256):
        if not _real_isinstance(value, str):
            raise TypeError("tags must be strings")
        item = _safe_text(value, 256)
        if item:
            # Capability/permission tags are provenance identities:
            # NFC twin is the same tag, invisible/phantom tag refused
            # (models clean these; model_construct bypasses them).
            item = _refuse_invisible(
                unicodedata.normalize("NFC", item), "tags")
            if not _has_visible_base(item):
                raise ValueError("tags must contain a visible character")
            if is_mixed_script_identifier(item):
                raise ValueError("tags must not mix confusable scripts")
            # Separator twins (central registry), mirroring the
            # models' _clean_identifier: "read\u2034only" alone was
            # refused by the model but persisted here under
            # model_construct as a parallel permission identity.
            if any(ch in IDENTIFIER_SEPARATOR_LOOKALIKES for ch in item):
                raise ValueError(
                    "tags must not contain separator look-alikes")
            # Exact repeat dedupes; a differently-spelled visual twin
            # ("she11" beside "shell", "Shell"/"shell", Nd/box
            # respellings) is refused instead of attesting a second
            # capability/permission in the provenance envelope.
            if item not in cleaned:
                key = _tag_identity_key(item)
                if key in seen_keys:
                    raise ValueError(
                        "tags must not contain visual-twin tags")
                seen_keys[key] = item
            cleaned.add(item)
    # Past the model cap the tail was silently dropped from the
    # envelope: attested capabilities were not the recorded ones.
    # Fail closed like the model (max_length=64) instead.
    if len(cleaned) > 64:
        raise ValueError("tags must have at most 64 entries")
    return sorted(cleaned)


def _canonical_json(value) -> str:
    # allow_nan=False (probe 2026-12-17): bare dumps emitted NaN/Infinity
    # tokens that are not JSON and that this project's own strict parsers
    # refuse on readback, yet _json_digest attested them. Redaction maps
    # non-finite floats to None upstream; the emitter itself must still
    # fail closed instead of minting invalid JSON for any future caller.
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=_safe_str,
            allow_nan=False,
        )
    except BaseException:
        raise ValueError("value is not canonical JSON") from None


def _utf8(text: str, field: str) -> bytes:
    try:
        return text.encode("utf-8")
    except UnicodeEncodeError as exc:
        # Lone surrogates are not persistable text; fail closed with a
        # clean ValueError instead of a codec crash mid-ingest.
        raise ValueError(f"{field} is not valid unicode text") from exc


def _json_digest(value) -> str:
    return sha256(_utf8(_canonical_json(value), "json")).hexdigest()


def _child_uuid(run_uuid: str, kind: str, index: int) -> str:
    """Return a stable UUID for one bounded child position within a TaskRun."""
    return str(uuid5(NAMESPACE_URL, f"fractal-experience:{run_uuid}:{kind}:{index}"))


def _hashable_stack_value(value):
    value = redact_value(value)
    if _real_isinstance(value, str):
        return _norm(value)
    if _real_isinstance(value, dict):
        return {_norm(_safe_str(key)): _hashable_stack_value(item) for key, item in value.items()}
    if _real_isinstance(value, (list, tuple)):
        return [_hashable_stack_value(item) for item in value]
    if _real_isinstance(value, float) and not math.isfinite(value):
        return None
    if _real_isinstance(value, (bool, int, float)) or value is None:
        return value
    return _norm(_safe_str(value))


def _plain_stack(stack) -> dict:
    """Bounded base-class snapshot of the stack mapping.

    A dict subclass with lying items() invented stack entries for the
    context hash over empty storage; scanning a hostile mapping whole
    before the 256-entry cap was an unbounded copy. First 4096 stored
    pairs only; downstream caps/sorts unchanged for honest stacks.
    """
    if not _real_isinstance(stack, dict):
        return {}
    return dict(islice(dict.items(stack), 4096))


def compute_context_hash(req: ExperienceIngestRequest) -> str:
    """Hash the experience context (repo/project/task/stack), v3 encoding.

    The v1 encoding joined fields with ``|`` and stack entries with
    ``key=value``, so different contexts collided. v2 hashed a canonical
    JSON payload but keyed stack by normalised name, so norm-colliding
    keys overwrote each other. v3 hashes sorted [norm_key, value] pairs.
    Hashes of previously stored runs keep their older value; they match
    again after re-ingest, and retrieval by a freshly computed hash will
    not see them until then.
    """
    # Past the model cap (256 entries) the hash silently covered only
    # the first-inserted 256 while ingest stored the first-sorted 256:
    # the same context hashed differently by insertion order and the
    # attested hash did not describe the stored stack. Fail closed.
    if _real_isinstance(req.stack, dict) and dict.__len__(req.stack) > MAX_STACK_ENTRIES:
        raise ValueError("stack must have at most 256 entries")
    stack = redact_value(_plain_stack(req.stack)) if _real_isinstance(req.stack, dict) else {}
    if not _real_isinstance(stack, dict):
        stack = {}
    # v3: stack is a sorted list of [norm_key, value] pairs, not a dict.
    # The v2 dict silently overwrote norm-colliding keys ({"A": "1",
    # "a": "2"} hashed as {"a": "2"}) and depended on insertion order
    # for equal norm keys. Pairs keep every entry and sort canonically.
    pairs = [
        [_norm(_safe_str(key)), _hashable_stack_value(value)]
        for key, value in list(stack.items())[:MAX_STACK_ENTRIES]
    ]
    pairs.sort(key=lambda pair: (pair[0], _canonical_json(pair[1])))
    payload = {
        "v": 3,
        "repo": _norm(redact_text(_plain_str(req.repo, "repo")) or "") if req.repo is not None else "",
        "project": _norm(redact_text(_plain_str(req.project, "project")) or "") if req.project is not None else "",
        "task_type": _norm(redact_text(_plain_str(req.task_type, "task_type")) or "") if req.task_type is not None else "",
        "stack": pairs,
    }
    return _json_digest(payload)


def _tool_chain(tool_calls) -> list[str]:
    chain = []
    for call in tool_calls:
        name = _norm(redact_text(call.tool) or "")[:512]
        if name:
            chain.append(name)
    return chain


def _redact_value(value, *, key: str | None = None):
    """Compatibility wrapper around the single Experience redaction policy."""
    return redact_value(value, key=key)


def canonical_tool_args(args: dict | None) -> tuple[str | None, str | None]:
    """Encode redacted structured tool arguments as deterministic Neo4j-safe scalar JSON.

    Tool args are an API-shaped JSON structure. Unexpected Python objects must
    fail closed instead of being coerced to implementation-dependent strings
    (unlike `_canonical_json`, this never passes `default=str`). Secret-bearing
    keys/values are redacted before the args are ever serialized or hashed, so
    no digest or persisted JSON can be used to recover a redacted secret.

    Oversized args are not stored whole: the persisted JSON becomes an
    explicit truncation marker carrying the digest of the full redacted
    encoding, so the omission is visible instead of a megabyte graph property.
    """
    if args is None:
        return None, None
    if not _real_isinstance(args, dict):
        raise TypeError("tool args must be a dict or None")
    safe_args = _redact_value(args)
    try:
        encoded = json.dumps(safe_args, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except BaseException:
        # A nested hostile object survives redaction as itself and
        # the encoder's type checks consult its __class__.
        raise TypeError("tool args must be JSON values") from None
    digest = sha256(_utf8(encoded, "tool args")).hexdigest()
    if len(encoded) > MAX_ARGS_JSON_CHARS:
        marker = json.dumps(
            {"_truncated": True, "chars": len(encoded), "sha256": digest},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return marker, digest
    return encoded, digest


def _args_digest(args) -> str | None:
    return canonical_tool_args(args)[1]


def build_experience_provenance_envelope(req: ExperienceIngestRequest) -> dict:
    """Build a deterministic, non-authoritative provenance envelope.

    The envelope records what the caller supplied about a historical run. It does
    not infer trust, correctness, applicability, permissions, or promotion state.
    Raw tool arguments and outputs are deliberately excluded; only an args digest
    is included for lineage comparison. Only the persisted (capped) tool calls
    are enveloped; the omitted count is stated, not hidden.
    """
    run_provenance = req.provenance
    if run_provenance is not None and not _real_isinstance(
            run_provenance, ExperienceProvenance):
        raise TypeError("provenance must be ExperienceProvenance or None")
    tool_entries: list[dict] = []
    all_tool_calls = _snapshot_list(req.tool_calls, "tool_calls")

    for index, call in enumerate(all_tool_calls[:MAX_TOOL_CALLS]):
        tool_provenance = call.provenance
        if tool_provenance is not None and not _real_isinstance(
                tool_provenance, ToolCallProvenance):
            raise TypeError(
                "tool provenance must be ToolCallProvenance or None")
        tool_entries.append(
            {
                "index": index,
                "tool": _clean_optional(call.tool, identifier=True),
                # Version/state are Literal fields in the model; stored
                # verbatim they carried secrets/control chars into the
                # provenance JSON under model_construct. Re-check here.
                "provenance_version": (
                    _checked_choice(
                        tool_provenance.version,
                        (TOOL_PROVENANCE_VERSION,),
                        "tool provenance version",
                    )
                    if tool_provenance is not None
                    else TOOL_PROVENANCE_VERSION
                ),
                "provenance_state": (
                    _checked_choice(
                        tool_provenance.provenance_state,
                        _PROVENANCE_STATES,
                        "tool provenance_state",
                    )
                    if tool_provenance is not None
                    else "unknown"
                ),
                "canonical_tool_id": (
                    _clean_optional(tool_provenance.canonical_tool_id, identifier=True)
                    if tool_provenance is not None
                    else None
                ),
                "tool_version": (
                    _clean_optional(tool_provenance.tool_version, identifier=True) if tool_provenance else None
                ),
                "tool_schema_digest": (
                    _clean_optional(tool_provenance.tool_schema_digest, identifier=True)
                    if tool_provenance is not None
                    else None
                ),
                "capabilities": _canonical_string_list(
                    tool_provenance.capabilities if tool_provenance else []
                ),
                "permission_scope": _canonical_string_list(
                    tool_provenance.permission_scope if tool_provenance else []
                ),
                "trace_id": (
                    _clean_optional(tool_provenance.trace_id, identifier=True) if tool_provenance else None
                ),
                "parent_span_id": (
                    _clean_optional(tool_provenance.parent_span_id, identifier=True)
                    if tool_provenance is not None
                    else None
                ),
                "args_sha256": _args_digest(call.args),
                "exit_code": call.exit_code if type(call.exit_code) is int else None,
            }
        )

    # "complete" attesting fields that are all absent recorded
    # nothing (models refuse it; model_construct bypassed them).
    for entry in tool_entries:
        if entry["provenance_state"] == "complete":
            missing = [name for name in (
                "canonical_tool_id", "tool_version", "tool_schema_digest")
                if entry[name] is None]
            if missing:
                raise ValueError(
                    "complete tool provenance requires "
                    + ", ".join(missing))

    envelope = {
        "version": (
            _checked_choice(
                run_provenance.version,
                (EXPERIENCE_PROVENANCE_VERSION,),
                "provenance version",
            )
            if run_provenance is not None
            else EXPERIENCE_PROVENANCE_VERSION
        ),
        "provenance_state": (
            _checked_choice(
                run_provenance.provenance_state,
                _PROVENANCE_STATES,
                "provenance_state",
            )
            if run_provenance is not None
            else "unknown"
        ),
        "provider": _clean_optional(run_provenance.provider, identifier=True) if run_provenance else None,
        "model": _clean_optional(run_provenance.model, identifier=True) if run_provenance else None,
        "runtime_id": _clean_optional(run_provenance.runtime_id, identifier=True) if run_provenance else None,
        "os_name": _clean_optional(run_provenance.os_name, identifier=True) if run_provenance else None,
        "environment_id": (
            _clean_optional(run_provenance.environment_id, identifier=True) if run_provenance else None
        ),
        "capability_profile_hash": (
            _clean_optional(run_provenance.capability_profile_hash, identifier=True)
            if run_provenance is not None
            else None
        ),
        "trace_id": _clean_optional(run_provenance.trace_id, identifier=True) if run_provenance else None,
        "parent_span_id": (
            _clean_optional(run_provenance.parent_span_id, identifier=True) if run_provenance else None
        ),
        "repo": _clean_optional(req.repo, 2048),
        "branch": _clean_optional(req.branch, identifier=True),
        "commit": _clean_optional(req.commit, identifier=True),
        "tool_calls": tool_entries,
        "tool_calls_truncated": max(0, len(all_tool_calls) - MAX_TOOL_CALLS),
        "authoritative": False,
    }
    if envelope["provenance_state"] == "complete":
        missing = [name for name in (
            "provider", "model", "runtime_id", "environment_id")
            if envelope[name] is None]
        if missing:
            raise ValueError(
                "complete provenance requires " + ", ".join(missing))
    return envelope


def provenance_envelope_digest(req: ExperienceIngestRequest) -> str:
    return _json_digest(build_experience_provenance_envelope(req))


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    # Exact type + standard tz only (models enforce the tz half;
    # model_construct bypassed both): a datetime subclass or foreign
    # tzinfo can lie in isoformat()/utcoffset() and forge the stored
    # ordering the run is later retrieved by.
    if type(value) is not datetime:
        raise TypeError(f"expected datetime or None, got {safe_type_name(value)}")
    if value.tzinfo is not None and type(value.tzinfo) not in (
            timezone, ZoneInfo):
        raise ValueError("timestamps must use a standard timezone")
    # A naive timestamp was stored without an offset, making ordering against
    # aware rows meaningless. Treat naive as UTC, as the model validator does.
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _checked_number(value, field: str, *, minimum: float | None = None, maximum: float | None = None):
    if value is None:
        return None
    # Exact types only: an int/float subclass with lying __lt__/__gt__
    # walked straight past the bounds and was stored as-is.
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be a number")
    if type(value) is float and not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    if minimum is not None and value < minimum:
        raise ValueError(f"{field} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{field} must be <= {maximum}")
    return value


def _checked_int(value, field: str, *, minimum: int | None = None, maximum: int | None = None):
    if value is None:
        return None
    if type(value) is not int:
        raise ValueError(f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{field} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{field} must be <= {maximum}")
    return value


async def ingest_experience(graphiti, req: ExperienceIngestRequest) -> dict:
    """Persist one structured task-run experience without LLM extraction.

    Children are written with one UNWIND query per kind (at most ~11 queries
    total) instead of one round trip per file/tool/test/error (up to 251).
    Re-ingesting the same run_id replaces the run: stale children and stale
    project/repo/file relationships from a previous, larger version are
    removed, and an erased (tombstoned/deleted/quarantined) run_id is refused
    instead of being silently resurrected or stored invisibly.
    """
    if req.run_id is not None and not _real_isinstance(req.run_id, str):
        raise TypeError("run_id must be a string or None")
    # Identity is never silently rewritten: truncation collided distinct
    # run_ids sharing a 200-char prefix (one replaced the other), and
    # control/secret material rode into the uuid and logs verbatim.
    run_uuid = _plain_str(req.run_id, "run_id", max_raw=200).strip() if req.run_id is not None else ""
    # NFC: NFD run_id is the same run as its NFC twin (model normalises;
    # model_construct does not), never a parallel TaskRun partition.
    run_uuid = unicodedata.normalize("NFC", run_uuid)
    _refuse_invisible(run_uuid, "run_id", identifier=True)
    if run_uuid and is_mixed_script_identifier(run_uuid):
        raise ValueError("run_id must not mix confusable scripts")
    if run_uuid and redact_text(run_uuid) != run_uuid:
        raise ValueError("run_id must not contain secret material")
    run_uuid = run_uuid or str(uuid4())
    status = _checked_choice(req.status, _STATUSES, "status")
    now_dt = datetime.now(timezone.utc)
    now = now_dt.isoformat()
    started = _aware(req.started_at) or now_dt
    ended = _aware(req.ended_at) or now_dt
    if ended < started:
        raise ValueError("ended_at must not be before started_at")
    quality_score = _checked_number(req.quality_score, "quality_score", minimum=0.0, maximum=1.0)
    duration_ms = _checked_int(req.duration_ms, "duration_ms", minimum=0, maximum=315_576_000_000)
    group_id = get_config().memory.experience_group_id

    # Bound first: nothing past a cap is hashed, enveloped or written.
    # Snapshots by index: a list subclass with lying __len__/__iter__
    # falsified truncated accounting or hung the affected-files scan.
    all_tool_calls = _snapshot_list(req.tool_calls, "tool_calls")
    all_test_runs = _snapshot_list(req.test_runs, "test_runs")
    all_errors = _snapshot_list(req.errors, "errors")
    all_files = _snapshot_list(req.affected_files, "affected_files")
    tool_calls = all_tool_calls[:MAX_TOOL_CALLS]
    test_runs = all_test_runs[:MAX_TEST_RUNS]
    errors = all_errors[:MAX_ERRORS]
    affected_files: list[str] = []
    seen_files: set[str] = set()
    for raw_path in all_files:
        path = _safe_text(raw_path, 4096)
        if path:
            # File path is a MERGE identity: NFC twin is the same file,
            # invisible/blank twin must not mint a parallel File node.
            path = _refuse_invisible(
                unicodedata.normalize("NFC", path), "affected_files"
            )
            if not _has_visible_base(path):
                raise ValueError(
                    "affected_files must contain a visible character")
        if path and path not in seen_files:
            seen_files.add(path)
            affected_files.append(path)
            if len(affected_files) >= MAX_AFFECTED_FILES:
                break
    truncated = {
        "affected_files": max(0, len(all_files) - len(affected_files)),
        "tool_calls": max(0, len(all_tool_calls) - len(tool_calls)),
        "test_runs": max(0, len(all_test_runs) - len(test_runs)),
        "errors": max(0, len(all_errors) - len(errors)),
    }

    task_type = _clean_optional(req.task_type, 200, identifier=True) or "generic"
    project = _clean_optional(req.project, 2048)
    repo = _clean_optional(req.repo, 2048)
    context_hash = compute_context_hash(req)
    tool_chain = _tool_chain(tool_calls)
    tool_chain_hash = _json_digest(tool_chain) if tool_chain else None

    stack = redact_value(_plain_stack(req.stack)) if _real_isinstance(req.stack, dict) else {}
    if not _real_isinstance(stack, dict):
        stack = {}
    stack_items = sorted(stack.items(), key=lambda item: _safe_str(item[0]))[:MAX_STACK_ENTRIES]
    # Truncated keys can collide ("x"*256+"A" vs +"B"): keep the first
    # entry instead of silently overwriting it, as redaction does.
    bounded_stack: dict[str, object] = {}
    for key, value in stack_items:
        clean_key = _plain_str(_safe_str(key), "stack key")[:256]
        if clean_key not in bounded_stack:
            bounded_stack[clean_key] = value
    # Fail closed on non-JSON stack values before any durable write.
    try:
        stack_json = json.dumps(bounded_stack, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except BaseException:
        raise ValueError("stack must contain JSON values") from None
    _utf8(stack_json, "stack")
    if len(stack_json) > MAX_ARGS_JSON_CHARS:
        stack_json = json.dumps(
            {"_truncated": True, "chars": len(stack_json),
             "sha256": sha256(_utf8(stack_json, "stack")).hexdigest()},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )

    def _kv_part(text: str) -> str:
        # stack_kv is line-shaped search/log material: a key or value
        # carrying newline/NUL/ESC or "=" forged extra kv entries.
        return "".join(
            "_" if ch == "=" or ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS or ch in _FORMAT_MN
            or unicodedata.category(ch) in _INVISIBLE_CATEGORIES
            or unicodedata.category(ch) == "Me"
            or "\ufe00" <= ch <= "\ufe0f"
            or "\U000e0100" <= ch <= "\U000e01ef" else ch
            for ch in text
        )

    stack_kv = [
        f"{_kv_part(key)}={_kv_part(_safe_text(_safe_str(value), 512) or '')}"
        for key, value in bounded_stack.items()
    ]

    canonical_tool_calls = [(call, *canonical_tool_args(call.args)) for call in tool_calls]

    bounded_req = req.model_copy(update={"tool_calls": tool_calls})
    provenance_envelope = build_experience_provenance_envelope(bounded_req)
    provenance_envelope["tool_calls_truncated"] = truncated["tool_calls"]
    provenance_json = _canonical_json(provenance_envelope)
    provenance_digest = sha256(_utf8(provenance_json, "provenance")).hexdigest()

    # Validate child numbers before the first durable write, so a malformed
    # child (e.g. via model_construct) cannot leave a half-written run.
    for call in tool_calls:
        if _clean_optional(call.tool, identifier=True) is None:
            raise ValueError("tool must not be blank")
        _checked_int(call.exit_code, "exit_code", minimum=-2_147_483_648, maximum=2_147_483_647)
        _checked_int(call.duration_ms, "duration_ms", minimum=0, maximum=315_576_000_000)
    for test_run in test_runs:
        _clean_optional(test_run.framework, identifier=True)  # refuse invisible before writes
        # A verdict for an empty command attests a test run nobody
        # can identify (model refuses; model_construct bypassed it),
        # and a non-bool verdict was silently stored as None.
        if test_run.passed is not None and type(test_run.passed) is not bool:
            raise ValueError("passed must be a boolean")
        command_text = _safe_text(test_run.command, 4000)
        if test_run.passed is not None and (
                command_text is None
                or not _has_visible_base(command_text)):
            raise ValueError(
                "test run with a passed verdict requires a command")
        _checked_int(test_run.duration_ms, "duration_ms", minimum=0, maximum=315_576_000_000)
    for error in errors:
        _clean_optional(error.error_type, identifier=True)  # refuse invisible before writes
        _checked_int(error.line, "line", minimum=0, maximum=2_147_483_647)

    driver = graphiti.driver

    async def _execute(query, **kwargs):
        # A hung driver hung ingest forever; bound every query.
        # bounded_await (2026-12-16 probe): the previous shield +
        # wait_for already discarded late replies, but a driver-raised
        # TimeoutError leaked its raw message masquerading as budget
        # expiry, a self-cancel masqueraded as outer cancellation, and
        # a Future subclass from execute_query kept its forged
        # cancel/callback surface. Only a real expiry is TimeoutError;
        # the abandoned reply is never attested (a timed-out write is
        # unknown, reconcile by re-read).
        return await bounded_await(
            driver.execute_query(query, **kwargs), _DRIVER_TIMEOUT_S)

    # Erasure guard: a soft-erased TaskRun keeps deleted=true (re-ingest used
    # to refill its content invisibly) and a hard-erased one leaves a
    # FractalErasure tombstone (re-ingest used to recreate the node).
    guard = await _execute(
        """
        OPTIONAL MATCH (tr:TaskRun {uuid:$uuid})
        OPTIONAL MATCH (t:FractalErasure {target_uuid:$uuid})
        RETURN coalesce(tr.deleted, false) AS deleted,
               coalesce(tr.erasure_quarantined, false) AS quarantined,
               t IS NOT NULL AS tombstoned
        """,
        uuid=run_uuid,
    )
    records = getattr(guard, "records", None)
    # Base-class reads: a list/dict subclass lying in __getitem__ hid a
    # deleted/quarantined/tombstoned row and resurrected the run.
    # Base-class __len__ too: a lying __len__ returning 0 (or raising)
    # hid the erased row above the base-class __getitem__ guard.
    if _real_isinstance(records, (list, tuple)) and (
        list.__len__(records) if _real_isinstance(records, list)
        else tuple.__len__(records)
    ) > 0:
        row = (list.__getitem__ if _real_isinstance(records, list)
               else tuple.__getitem__)(records, 0)
        def _flag(name):
            if _real_isinstance(row, dict):
                return dict.get(row, name)
            try:
                return row[name]
            except BaseException:
                raise ValueError(
                    "erasure guard row is unreadable; refusing ingest"
                ) from None
        if _flag("deleted") or _flag("quarantined") or _flag("tombstoned"):
            raise ValueError(
                "run_id was erased or quarantined; refusing to resurrect it"
            )

    await _execute(
        """
        MERGE (tr:TaskRun {uuid:$uuid})
        ON CREATE SET tr.created_at=$now
        SET tr.group_id=$gid,
            tr.task_type=$task_type,
            tr.goal=$goal,
            tr.project=$project,
            tr.repo=$repo,
            tr.branch=$branch,
            tr.commit=$commit,
            tr.stack_json=$stack_json,
            tr.stack_kv=$stack_kv,
            tr.affected_files=$affected_files,
            tr.started_at=$started_at,
            tr.ended_at=$ended_at,
            tr.status=$status,
            tr.error_type=$error_type,
            tr.quality_score=$quality_score,
            tr.duration_ms=$duration_ms,
            tr.context_hash=$context_hash,
            tr.tool_chain=$tool_chain,
            tr.tool_chain_hash=$tool_chain_hash,
            tr.provenance_version=$provenance_version,
            tr.provenance_state=$provenance_state,
            tr.provenance_digest=$provenance_digest,
            tr.provenance_json=$provenance_json,
            tr.provenance_provider=$provenance_provider,
            tr.provenance_model=$provenance_model,
            tr.provenance_runtime_id=$provenance_runtime_id,
            tr.provenance_os_name=$provenance_os_name,
            tr.provenance_environment_id=$provenance_environment_id,
            tr.provenance_capability_profile_hash=$provenance_capability_profile_hash,
            tr.trace_id=$trace_id,
            tr.parent_span_id=$parent_span_id
        """,
        uuid=run_uuid,
        now=now,
        gid=group_id,
        task_type=task_type,
        goal=_safe_text(req.goal, 4000),
        project=project,
        repo=repo,
        branch=_clean_optional(req.branch, identifier=True),
        commit=_clean_optional(req.commit, identifier=True),
        stack_json=stack_json,
        stack_kv=stack_kv,
        affected_files=affected_files,
        started_at=started.isoformat(),
        ended_at=ended.isoformat(),
        status=status,
        error_type=_clean_optional(req.error_type, identifier=True),
        quality_score=quality_score,
        duration_ms=duration_ms,
        context_hash=context_hash,
        tool_chain=tool_chain,
        tool_chain_hash=tool_chain_hash,
        provenance_version=provenance_envelope["version"],
        provenance_state=provenance_envelope["provenance_state"],
        provenance_digest=provenance_digest,
        provenance_json=provenance_json,
        provenance_provider=provenance_envelope["provider"],
        provenance_model=provenance_envelope["model"],
        provenance_runtime_id=provenance_envelope["runtime_id"],
        provenance_os_name=provenance_envelope["os_name"],
        provenance_environment_id=provenance_envelope["environment_id"],
        provenance_capability_profile_hash=provenance_envelope["capability_profile_hash"],
        trace_id=provenance_envelope["trace_id"],
        parent_span_id=provenance_envelope["parent_span_id"],
    )

    if project:
        await _execute(
            """
            MERGE (p:Project {name:$name})
            ON CREATE SET p.created_at=$now
            SET p.group_id=$gid
            WITH p
            MATCH (tr:TaskRun {uuid:$uuid})
            MERGE (tr)-[:IN_PROJECT]->(p)
            """,
            name=project,
            now=now,
            gid=group_id,
            uuid=run_uuid,
        )

    if repo:
        await _execute(
            """
            MERGE (r:Repo {name:$name})
            ON CREATE SET r.created_at=$now
            SET r.group_id=$gid
            WITH r
            MATCH (tr:TaskRun {uuid:$uuid})
            MERGE (tr)-[:IN_REPO]->(r)
            """,
            name=repo,
            now=now,
            gid=group_id,
            uuid=run_uuid,
        )

    if affected_files:
        await _execute(
            """
            MATCH (tr:TaskRun {uuid:$uuid})
            UNWIND $rows AS row
            MERGE (f:File {path:row.path})
            ON CREATE SET f.created_at=$now
            SET f.group_id=$gid
            MERGE (tr)-[:AFFECTED_FILE]->(f)
            """,
            uuid=run_uuid,
            now=now,
            gid=group_id,
            rows=[{"path": path} for path in affected_files],
        )

    tool_rows = []
    for index, (call, args_json, args_sha256) in enumerate(canonical_tool_calls):
        tool_entry = provenance_envelope["tool_calls"][index]
        tool_rows.append({
            "uuid": _child_uuid(run_uuid, "tool", index),
            "index": index,
            "tool": _clean_optional(call.tool, identifier=True) or "unknown",
            "command": _safe_text(call.command, 4000),
            "args_json": args_json,
            "exit_code": _checked_int(call.exit_code, "exit_code", minimum=-2_147_483_648, maximum=2_147_483_647),
            "duration_ms": _checked_int(call.duration_ms, "duration_ms", minimum=0, maximum=315_576_000_000),
            "stdout": _safe_text(call.stdout, 4000),
            "stderr": _safe_text(call.stderr, 4000),
            "provenance_version": tool_entry["provenance_version"],
            "provenance_state": tool_entry["provenance_state"],
            "canonical_tool_id": tool_entry["canonical_tool_id"],
            "tool_version": tool_entry["tool_version"],
            "tool_schema_digest": tool_entry["tool_schema_digest"],
            "capabilities": tool_entry["capabilities"],
            "permission_scope": tool_entry["permission_scope"],
            "args_sha256": args_sha256,
            "trace_id": tool_entry["trace_id"],
            "parent_span_id": tool_entry["parent_span_id"],
        })
    if tool_rows:
        await _execute(
            """
            MATCH (tr:TaskRun {uuid:$uuid})
            UNWIND $rows AS row
            MERGE (t:ToolCall {uuid:row.uuid})
            ON CREATE SET t.created_at=$now
            SET t.group_id=$gid, t.index=row.index, t.tool=row.tool,
                t.command=row.command, t.args_json=row.args_json,
                t.exit_code=row.exit_code, t.duration_ms=row.duration_ms,
                t.stdout=row.stdout, t.stderr=row.stderr,
                t.provenance_version=row.provenance_version,
                t.provenance_state=row.provenance_state,
                t.canonical_tool_id=row.canonical_tool_id,
                t.tool_version=row.tool_version,
                t.tool_schema_digest=row.tool_schema_digest,
                t.capabilities=row.capabilities,
                t.permission_scope=row.permission_scope,
                t.args_sha256=row.args_sha256,
                t.trace_id=row.trace_id,
                t.parent_span_id=row.parent_span_id
            MERGE (tr)-[:HAS_TOOLCALL]->(t)
            """,
            uuid=run_uuid,
            now=now,
            gid=group_id,
            rows=tool_rows,
        )

    test_rows = [{
        "uuid": _child_uuid(run_uuid, "test", index),
        "index": index,
        "framework": _clean_optional(test_run.framework, identifier=True),
        "command": _safe_text(test_run.command, 4000),
        "passed": test_run.passed if _real_isinstance(test_run.passed, bool) else None,
        "duration_ms": _checked_int(test_run.duration_ms, "duration_ms", minimum=0, maximum=315_576_000_000),
        "summary": _safe_text(test_run.summary, 2000),
    } for index, test_run in enumerate(test_runs)]
    if test_rows:
        await _execute(
            """
            MATCH (tr:TaskRun {uuid:$uuid})
            UNWIND $rows AS row
            MERGE (t:TestRun {uuid:row.uuid})
            ON CREATE SET t.created_at=$now
            SET t.group_id=$gid, t.index=row.index, t.framework=row.framework,
                t.command=row.command, t.passed=row.passed,
                t.duration_ms=row.duration_ms, t.summary=row.summary
            MERGE (tr)-[:HAS_TESTRUN]->(t)
            """,
            uuid=run_uuid,
            now=now,
            gid=group_id,
            rows=test_rows,
        )

    error_rows = [{
        "uuid": _child_uuid(run_uuid, "error", index),
        "index": index,
        "error_type": _clean_optional(error.error_type, identifier=True) or "unknown",
        "message": _safe_text(error.message, 2000),
        "stack": _safe_text(error.stack, 8000),
        "file": _safe_text(error.file, 4096),
        "line": _checked_int(error.line, "line", minimum=0, maximum=2_147_483_647),
    } for index, error in enumerate(errors)]
    if error_rows:
        await _execute(
            """
            MATCH (tr:TaskRun {uuid:$uuid})
            UNWIND $rows AS row
            MERGE (e:ErrorEvent {uuid:row.uuid})
            ON CREATE SET e.created_at=$now
            SET e.group_id=$gid, e.index=row.index, e.error_type=row.error_type,
                e.message=row.message, e.stack=row.stack, e.file=row.file,
                e.line=row.line
            MERGE (tr)-[:FAILED_WITH]->(e)
            """,
            uuid=run_uuid,
            now=now,
            gid=group_id,
            rows=error_rows,
        )

    # Replace semantics for a re-ingested run_id: children/relationships that
    # belonged to the previous version but not to this one must not survive
    # as phantom experience (old errors after a corrected re-ingest, etc.).
    keep_child_uuids = (
        [row["uuid"] for row in tool_rows]
        + [row["uuid"] for row in test_rows]
        + [row["uuid"] for row in error_rows]
    )
    await _execute(
        """
        MATCH (tr:TaskRun {uuid:$uuid})-[:HAS_TOOLCALL|HAS_TESTRUN|FAILED_WITH]->(child)
        WHERE NOT child.uuid IN $keep
        DETACH DELETE child
        """,
        uuid=run_uuid,
        keep=keep_child_uuids,
    )
    await _execute(
        """
        MATCH (tr:TaskRun {uuid:$uuid})-[r:AFFECTED_FILE]->(f:File)
        WHERE NOT f.path IN $keep
        DELETE r
        """,
        uuid=run_uuid,
        keep=affected_files,
    )
    await _execute(
        """
        MATCH (tr:TaskRun {uuid:$uuid})-[r:IN_PROJECT|IN_REPO]->(n)
        WHERE NOT ((type(r) = 'IN_PROJECT' AND n.name = $project)
                   OR (type(r) = 'IN_REPO' AND n.name = $repo))
        DELETE r
        """,
        uuid=run_uuid,
        project=project,
        repo=repo,
    )

    return {
        "status": "ok",
        "run_id": run_uuid,
        "context_hash": context_hash,
        "provenance": {
            "version": provenance_envelope["version"],
            "digest": provenance_digest,
            "state": provenance_envelope["provenance_state"],
            "authoritative": False,
        },
        "created": {
            "tool_calls": len(tool_rows),
            "test_runs": len(test_rows),
            "errors": len(error_rows),
        },
        "truncated": truncated,
    }
