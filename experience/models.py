from __future__ import annotations

import copy as _copy
import math
import unicodedata
from itertools import islice
from zoneinfo import ZoneInfo
from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator,
)

from core.access_gate import _identity_key
from core.text_utils import (
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    is_mixed_script_identifier,
    MC_VIRAMA_GLYPHS,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
)

from .redaction import redact_value


Status = Literal["success", "failure", "partial", "timeout", "aborted"]
ProvenanceState = Literal["unknown", "partial", "complete"]

# Bounds keep one experience payload from becoming an unbounded memory/graph
# write. The writer additionally caps how many children are persisted and
# reports the omission; these model caps only reject absurd payloads early.
_ShortStr = Annotated[str, StringConstraints(max_length=512)]
_NameStr = Annotated[str, StringConstraints(max_length=2048)]
_TextStr = Annotated[str, StringConstraints(max_length=100_000)]
_ListItem = Annotated[str, StringConstraints(max_length=256)]


def _real_isinstance(value: Any, types: Any) -> bool:
    """isinstance without the __class__ hook.

    A hostile __class__ property raised KeyboardInterrupt/SystemExit
    (with a secret) verbatim out of every validator below, and a
    __class__=str/dict/bool spoof crashed base-class reads with a raw
    TypeError or was attested as a real bool in _plain_data. Real
    subclasses still pass and are read via the base class everywhere.
    """
    return issubclass(type(value), types)


def _refuse_class_hook(value: Any, field: str) -> Any:
    """Refuse objects defining a __class__ hook before pydantic sees them.

    _real_isinstance keeps our own checks hook-free, but a hostile
    object passed through to pydantic still hit ABC isinstance checks
    there: the raised secret was logged verbatim as "Exception
    ignored" (36 lines in probe stderr) even though validation
    refused cleanly. No honest payload type defines __class__.
    """
    if any("__class__" in vars(cls)
           for cls in type(value).__mro__ if cls is not object):
        raise ValueError(f"{field} must not define a __class__ hook")
    return value


def _reject_bool(value: Any, field: str) -> Any:
    # bool is an int subclass: True must not silently become exit_code=1,
    # duration_ms=1 or quality_score=1.0 in recorded experience.
    _refuse_class_hook(value, field)
    if _real_isinstance(value, bool):
        raise ValueError(f"{field} must be a number, not a boolean")
    return value


def _exact_int(value: Any, field: str) -> Any:
    # "1"/1.0/True must not silently become a recorded exit code, duration
    # or line number (same strictness ExperienceQuery.limit already had).
    if value is not None and type(value) is not int:
        raise ValueError(f"{field} must be an int")
    return value


def _plain_str(value: str, field: str, max_raw: int) -> str:
    """Rebuild a plain str without subclass hooks, bounded before copying.

    A str subclass overriding strip() forged tool/run_id "owner" from
    "mallory"; the raw-length cap also refuses a multi-megabyte padding
    shell around a short identifier before any strip/scan runs.
    """
    raw_len = str.__len__(value)
    if raw_len > max_raw:
        raise ValueError(f"{field} is too long")
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


_INVISIBLE = ("Cc", "Cf", "Cs", "Zl", "Zp", "Cn", "Co")
# Blank glyphs render as nothing but are not Cf: braille blank, Hangul
# fillers, object replacement etc. minted invisible identifier twins
# ("shell" vs "shell\u2800") beside the honest spelling.
# Egyptian full/half blank (U+13441/U+13442, Lo) and musical null
# notehead (U+1D159, So) included: a blank alone attested a tool/project.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159"
)
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so the Cc/Cf
# refusal missed them; twins were refused only incidentally by the
# mixed-script check, which is a heuristic, not this guarantee.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc viramas render as nothing after a base letter, so "owner" + U+A9C0
# minted an invisible twin identifier/name past the blank-glyph refusal
# (same nine read_receipts/authorship already refuse; visible Mc vowel
# signs such as Devanagari stay legitimate).
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _has_visible_base(value: str) -> bool:
    return any(
        ch not in _BLANK_GLYPHS
        and (
            unicodedata.category(ch)[0] in "LN"
            or unicodedata.category(ch) == "So"
        )
        for ch in value
    )


def _refuse_invisible(value: str, field: str, *, identifier: bool = False) -> str:
    previous = ""
    for ch in value:
        category = unicodedata.category(ch)
        if (
            category in _INVISIBLE or category == "Me"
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
        # Internal non-ASCII space (NBSP/ideographic) is an invisible twin
        # separator in an identifier; in names/paths it can be typography.
        if identifier and category == "Zs" and ch != " ":
            raise ValueError(f"{field} must not contain control or invisible characters")
        previous = ch
    # L/N/So only: bare "$"/"€"/"+" (Sc/Sm) attested a phantom
    # run/tool identity no reader can name ("$100"/"☀" kept).
    if identifier and value and not _has_visible_base(value):
        raise ValueError(f"{field} must contain a visible character")
    return value


def _bounded_list(value: Any, field: str, max_scan: int) -> Any:
    """Snapshot a list/tuple by index, refusing endless/oversized scans.

    A list subclass with a lying __iter__ hung tag cleaning forever, and
    the field max_length is only checked after before-validators ran.
    Non-list values pass through for pydantic to judge.
    """
    _refuse_class_hook(value, field)
    if _real_isinstance(value, list):
        count = list.__len__(value)
        if count > max_scan:
            raise ValueError(f"{field} has too many items")
        return [list.__getitem__(value, i) for i in range(count)]
    if _real_isinstance(value, tuple):
        count = tuple.__len__(value)
        if count > max_scan:
            raise ValueError(f"{field} has too many items")
        return [tuple.__getitem__(value, i) for i in range(count)]
    return value


def _bounded_iterable(value: Any, field: str, max_scan: int) -> Any:
    """Bounded snapshot for list fields fed by a generator/set.

    _bounded_list alone let a generator through to pydantic, which
    consumed it whole (200k items in probe; endless hung validation)
    before the field cap was ever checked.
    """
    _refuse_class_hook(value, field)
    if _real_isinstance(value, (list, tuple)):
        return _bounded_list(value, field, max_scan)
    if _real_isinstance(value, (str, bytes, dict)) or value is None:
        return value
    try:
        iterator = iter(value)
    except TypeError:
        return value
    items = list(islice(iterator, max_scan + 1))
    if len(items) > max_scan:
        raise ValueError(f"{field} has too many items")
    return items


class _FrozenDict(dict):
    """Dict that refuses mutation: a validated payload stays validated.

    Nested mutation used to bypass every model guarantee after
    construction (req.stack["api_key"] = secret re-entered the redacted
    payload; args grew past their caps). Reads, equality, JSON encoding
    and dict.items() behave as a plain dict; writes raise TypeError.
    """

    def _refuse(self, *args, **kwargs):
        raise TypeError("validated experience payload is immutable")

    __setitem__ = _refuse
    __delitem__ = _refuse
    __ior__ = _refuse
    clear = _refuse
    pop = _refuse
    popitem = _refuse
    setdefault = _refuse
    update = _refuse

    # Copying stays legitimate (writer/model_copy paths deepcopy):
    # a copy is a new frozen container, never a mutable back door.
    def __copy__(self):
        return _FrozenDict(dict.items(self))

    def __deepcopy__(self, memo):
        copied = _FrozenDict()
        memo[id(self)] = copied
        dict.update(copied, _copy.deepcopy(dict(self), memo))
        return copied

    def __reduce__(self):
        return (_FrozenDict, (dict(self),))


class _FrozenList(list):
    """List twin of _FrozenDict (tool_calls.append past max_length)."""

    def _refuse(self, *args, **kwargs):
        raise TypeError("validated experience payload is immutable")

    __setitem__ = _refuse
    __delitem__ = _refuse
    __iadd__ = _refuse
    __imul__ = _refuse
    append = _refuse
    clear = _refuse
    extend = _refuse
    insert = _refuse
    pop = _refuse
    remove = _refuse
    reverse = _refuse
    sort = _refuse

    def __copy__(self):
        return _FrozenList(list.__iter__(self))

    def __deepcopy__(self, memo):
        copied = _FrozenList()
        memo[id(self)] = copied
        list.extend(copied, _copy.deepcopy(list(self), memo))
        return copied

    def __reduce__(self):
        return (_FrozenList, (list(self),))


def _freeze(value: Any) -> Any:
    """Deep-freeze plain containers; scalars and child models pass."""
    _refuse_class_hook(value, "payload")
    if _real_isinstance(value, dict):
        return _FrozenDict(
            (key, _freeze(item)) for key, item in dict.items(value))
    if _real_isinstance(value, list):
        return _FrozenList(_freeze(item) for item in list.__iter__(value))
    if _real_isinstance(value, tuple):
        return tuple(_freeze(item) for item in tuple.__iter__(value))
    if _real_isinstance(value, (set, frozenset)):
        base = frozenset if _real_isinstance(value, frozenset) else set
        return frozenset(_freeze(item) for item in base.__iter__(value))
    return value


def _plain_data(
    value: Any, field: str, *, max_nodes: int, max_depth: int,
    max_str: int, max_total_str: int, _depth: int = 0,
    _budget: list[int] | None = None, _ancestors: frozenset = frozenset(),
) -> Any:
    """Bounded plain-data copy: the model owns args/stack/result items.

    Caller mutation after construction must not rewrite a validated
    request, a 200k-entry or 5000-deep args dict must not be accepted
    whole, and a hostile dict/list/str subclass must not forge content.
    Cycles become "[CYCLE]" (the redaction layer's existing marker).
    Anything that is not plain JSON-shaped data (str/number/bool/None,
    dict/list/tuple/set) is refused: a Box()/bytearray passed through
    as a live caller reference, mutated after validation, and crashed
    model_dump_json with a raw PydanticSerializationError. Returned
    containers are frozen so the validated copy cannot be mutated
    back into an unvalidated (or secret-bearing, or over-cap) payload.
    """
    _refuse_class_hook(value, field)
    if _budget is None:
        _budget = [max_nodes, max_total_str]
    _budget[0] -= 1
    if _budget[0] < 0:
        raise ValueError(f"{field} has too many entries")
    if _real_isinstance(value, str):
        plain = _plain_str(value, field, max_str)
        _budget[1] -= len(plain)
        if _budget[1] < 0:
            raise ValueError(f"{field} text is too large")
        return plain
    if _real_isinstance(value, bool) or value is None:
        return value
    if _real_isinstance(value, float):
        # NaN/inf attested here became invalid JSON tokens downstream
        # (writer json.dumps); a float subclass must not forge either.
        plain_float = float.__float__(value)
        if not math.isfinite(plain_float):
            raise ValueError(f"{field} number must be finite")
        return plain_float
    if _real_isinstance(value, int):
        # Plain int first: an int subclass __lt__/__gt__ raised raw
        # BaseExceptions (or lied about the bound) in the comparison.
        plain_int = int.__int__(value)
        if not -(10**100) < plain_int < 10**100:
            raise ValueError(f"{field} integer is too large")
        return plain_int
    if _real_isinstance(value, (dict, list, tuple, set, frozenset)):
        if _depth >= max_depth:
            raise ValueError(f"{field} is nested too deeply")
        if id(value) in _ancestors:
            return "[CYCLE]"
        ancestors = _ancestors | {id(value)}
        kwargs = dict(max_nodes=max_nodes, max_depth=max_depth, max_str=max_str,
                      max_total_str=max_total_str, _depth=_depth + 1,
                      _budget=_budget, _ancestors=ancestors)
        if _real_isinstance(value, dict):
            if dict.__len__(value) > max_nodes:
                raise ValueError(f"{field} has too many entries")
            copied: dict = {}
            for key in dict.keys(value):
                plain_key = _plain_data(key, field, **kwargs)
                if plain_key in copied:
                    # A forged-eq key shadowed the honest key after the
                    # plain rebuild; refuse instead of last-wins.
                    raise ValueError(f"{field} has duplicate keys")
                copied[plain_key] = _plain_data(
                    dict.__getitem__(value, key), field, **kwargs)
            return _FrozenDict(copied)
        if _real_isinstance(value, (set, frozenset)):
            # A set returned as-is stayed caller-mutable: adding an
            # item after validation rewrote the validated request.
            # frozenset keeps equality with the caller's set.
            base = frozenset if _real_isinstance(value, frozenset) else set
            if base.__len__(value) > max_nodes:
                raise ValueError(f"{field} has too many entries")
            items = [_plain_data(item, field, **kwargs)
                     for item in base.__iter__(value)]
            return frozenset(items)
        items = _bounded_list(value, field, max_nodes)
        copied = [_plain_data(item, field, **kwargs) for item in items]
        return tuple(copied) if _real_isinstance(value, tuple) else _FrozenList(copied)
    raise ValueError(
        f"{field} must contain only plain data "
        "(str, number, bool, None, dict, list, tuple, set)")


# Strict boundary shared by every experience model: a misspelled field is a
# caller bug, not data to silently drop (statuz="failure" must not record a
# success), and assignment after construction re-validates, so a validated
# request cannot be mutated into status="hacked"/quality_score=nan.
# frozen=True: assignment re-validation alone still let a caller swap
# in a whole new unredacted stack/tool_calls list after construction;
# a validated request is a record, not a draft. Container fields are
# additionally deep-frozen by after-validators below.
_STRICT = ConfigDict(extra="forbid", validate_assignment=True, frozen=True)


class _StrictModel(BaseModel):
    model_config = _STRICT

    @model_validator(mode="before")
    @classmethod
    def _no_class_hook_fields(cls, data):
        # Fields without a before-validator (stdout, status, stamps,
        # nested provenance) would otherwise hand a hostile __class__
        # object straight to pydantic's ABC isinstance checks, which
        # log the raised secret verbatim. Nested models re-check
        # their own fields; plain-data fields recurse in _plain_data.
        _refuse_class_hook(data, "payload")
        if _real_isinstance(data, dict):
            for key, value in dict.items(data):
                _refuse_class_hook(key, "payload")
                _refuse_class_hook(value, "payload")
        return data


def _clean_identifier(value: Any, field: str) -> Any:
    """Strip an identifier and refuse invisible/control characters.

    run_id/task_type/tool/trace ids are keys and log material: a bidi or
    newline-bearing value would forge a visual twin of another run/tool.
    Free text fields (goal, command, stdout) are not identifiers and keep
    their content; the writer redacts and caps them.
    """
    _refuse_class_hook(value, field)
    if _real_isinstance(value, str):
        # Plain rebuild first (subclass strip() forged "owner"), raw cap
        # before stripping, NFC so an NFD twin is the same identifier,
        # Zl/Zp refused like Cc/Cf/Cs (they forge log lines visually).
        value = _plain_str(value, field, 8192).strip()
        value = unicodedata.normalize("NFC", value)
        _refuse_invisible(value, field, identifier=True)
        # Separator twins (central registry): "velan\u2034x" beside
        # honest "velan'''x" minted a parallel tool/run identity here
        # while every registry-consuming guard refused it (probed
        # 2026-12-16); NFC alone waves the whole prime family through.
        if any(ch in IDENTIFIER_SEPARATOR_LOOKALIKES for ch in value):
            raise ValueError(
                f"{field} must not contain separator look-alikes")
        if is_mixed_script_identifier(value):
            raise ValueError(f"{field} must not mix Cyrillic and Latin letters")
    return value


def _clean_name(value: Any, field: str) -> Any:
    """Plain, NFC, invisible-free name/path; blanks and spacing kept.

    project/repo/file/affected_files are not stripped or deduped here:
    the writer owns blank/duplicate accounting and secret redaction.
    Only forgery material (subclass hooks, bidi/Zl/Zp/control) is refused.
    """
    _refuse_class_hook(value, field)
    if _real_isinstance(value, str):
        value = unicodedata.normalize("NFC", _plain_str(value, field, 16384))
        _refuse_invisible(value, field)
        # Blank stays for writer accounting, but a non-blank name with
        # no visible base ("...", combining-only) attests a phantom
        # project/repo/file the reader cannot inspect.
        if value.strip() and not _has_visible_base(value):
            raise ValueError(f"{field} must contain a visible character")
    return value


def _clean_prose(value: Any, field: str) -> Any:
    """Phantom prose refusal: goal/command/summary/message.

    Blank stays (absent content), but "..." or combining-only text
    attested a recorded goal/command/result nobody can inspect.
    Raw stdout/stderr/stack text is not prose and stays verbatim.
    """
    _refuse_class_hook(value, field)
    if _real_isinstance(value, str):
        value = _plain_str(value, field, 262_144)
        if value.strip() and not _has_visible_base(value):
            raise ValueError(f"{field} must contain a visible character")
    return value


def _clean_optional_identifier(value: Any, field: str) -> Any:
    value = _clean_identifier(value, field)
    return value or None if _real_isinstance(value, str) else value


def _tag_identity_key(item: str) -> str:
    """Visual-twin key for capability/permission tags only.

    Central skeleton (core.access_gate._identity_key, the registry
    retrieval/search_strategies/dedupe use) before and after NFKC, so
    fullwidth/ligature spellings meet the honest tag; non-ASCII decimal
    digits fold to their value and box/block separators onto the dash
    (search_strategies mirror). Stored tags stay verbatim; the key only
    refuses a second, differently-spelled twin in the same list, so
    "she11" cannot attest beside "shell" as a separate capability and
    "Shell"/"shell" cannot double-count one permission. S/5, Z/2, B/8
    and rn/m stay distinct.
    """
    key = _identity_key(unicodedata.normalize("NFKC", _identity_key(item)))
    return "".join(
        str(unicodedata.decimal(ch))
        if unicodedata.category(ch) == "Nd"
        else "-" if ch in MODEL_SEPARATOR_BOX_LOOKALIKES
        else ch
        for ch in key)


def _clean_tag_list(value: Any, field: str) -> Any:
    value = _bounded_iterable(value, field, 1024)
    if _real_isinstance(value, (list, tuple)):
        # Bounded index snapshot + set dedupe: 20k tags took 4.7s in the
        # old O(n^2) `not in cleaned` scan before the 64-item field cap
        # was ever checked; an endless list subclass hung forever.
        cleaned: list[str] = []
        seen: set[str] = set()
        seen_keys: dict[str, str] = {}
        for item in _bounded_list(value, field, 1024):
            item = _clean_identifier(item, field)
            if _real_isinstance(item, str) and item and item not in seen:
                # Exact repeat dedupes above; a differently-spelled
                # visual twin of an earlier tag is refused, not
                # attested as a second capability/permission.
                key = _tag_identity_key(item)
                if key in seen_keys:
                    raise ValueError(
                        f"{field} must not contain visual-twin tags")
                seen_keys[key] = item
                seen.add(item)
                cleaned.append(item)
        return cleaned
    return value


class ToolCallProvenance(_StrictModel):
    """Optional recorded provenance for one observed tool call.

    These fields describe what was recorded about the historical call. They do
    not grant trust, permission, applicability, or execution authority.
    """

    version: Literal["tool-provenance-v0"] = "tool-provenance-v0"
    canonical_tool_id: _ShortStr | None = None
    tool_version: _ShortStr | None = None
    tool_schema_digest: _ShortStr | None = None
    capabilities: list[_ListItem] = Field(default_factory=list, max_length=64)
    permission_scope: list[_ListItem] = Field(default_factory=list, max_length=64)
    trace_id: _ShortStr | None = None
    parent_span_id: _ShortStr | None = None
    provenance_state: ProvenanceState = "unknown"

    @field_validator(
        "canonical_tool_id", "tool_version", "tool_schema_digest",
        "trace_id", "parent_span_id", mode="before",
    )
    @classmethod
    def _ids_clean(cls, value, info):
        return _clean_optional_identifier(value, info.field_name)

    @field_validator("capabilities", "permission_scope", mode="before")
    @classmethod
    def _tags_clean(cls, value, info):
        return _clean_tag_list(value, info.field_name)

    @field_validator("capabilities", "permission_scope", mode="after")
    @classmethod
    def _tags_frozen(cls, value):
        return _freeze(value)

    @model_validator(mode="after")
    def _complete_needs_key_fields(self):
        # "complete" with every field None attested a fully recorded
        # provenance that recorded nothing.
        if self.provenance_state == "complete":
            missing = [name for name in (
                "canonical_tool_id", "tool_version", "tool_schema_digest")
                if getattr(self, name) is None]
            if missing:
                raise ValueError(
                    "complete tool provenance requires "
                    + ", ".join(missing))
        return self


class ExperienceProvenance(_StrictModel):
    """Optional run-level provenance envelope metadata.

    `provenance_state` is caller-supplied evidence about recording completeness;
    it is never inferred as trust or authority by the ingest path.
    """

    version: Literal["experience-provenance-v0"] = "experience-provenance-v0"
    provider: _ShortStr | None = None
    model: _ShortStr | None = None
    runtime_id: _ShortStr | None = None
    os_name: _ShortStr | None = None
    environment_id: _ShortStr | None = None
    capability_profile_hash: _ShortStr | None = None
    trace_id: _ShortStr | None = None
    parent_span_id: _ShortStr | None = None
    provenance_state: ProvenanceState = "unknown"

    @field_validator(
        "provider", "model", "runtime_id", "os_name", "environment_id",
        "capability_profile_hash", "trace_id", "parent_span_id", mode="before",
    )
    @classmethod
    def _ids_clean(cls, value, info):
        return _clean_optional_identifier(value, info.field_name)

    @model_validator(mode="after")
    def _complete_needs_key_fields(self):
        # "complete" with every field None attested a fully recorded
        # provenance that recorded nothing; the key identity of the
        # run (who ran what, where) must actually be present.
        if self.provenance_state == "complete":
            missing = [name for name in (
                "provider", "model", "runtime_id", "environment_id")
                if getattr(self, name) is None]
            if missing:
                raise ValueError(
                    "complete provenance requires " + ", ".join(missing))
        return self


class ToolCallEvent(_StrictModel):
    tool: _ShortStr
    command: _TextStr | None = None
    args: dict[str, Any] | None = None
    exit_code: int | None = Field(default=None, ge=-2_147_483_648, le=2_147_483_647)
    duration_ms: int | None = Field(default=None, ge=0, le=315_576_000_000)
    stdout: _TextStr | None = None
    stderr: _TextStr | None = None
    provenance: ToolCallProvenance | None = None

    @field_validator("tool", mode="before")
    @classmethod
    def _tool_non_blank(cls, value):
        if _real_isinstance(value, str):
            value = _clean_identifier(value, "tool")
            if not value:
                raise ValueError("tool must not be blank")
        return value

    @field_validator("exit_code", "duration_ms", mode="before")
    @classmethod
    def _numbers_not_bool(cls, value, info):
        return _exact_int(value, info.field_name)

    @field_validator("command", mode="before")
    @classmethod
    def _command_prose(cls, value):
        return _clean_prose(value, "command")

    @field_validator("args", mode="before")
    @classmethod
    def _args_owned_bounded(cls, value):
        if _real_isinstance(value, dict):
            return _plain_data(value, "args", max_nodes=10_000, max_depth=32,
                               max_str=100_000, max_total_str=1_000_000)
        return value

    @field_validator("args", mode="after")
    @classmethod
    def _args_frozen(cls, value):
        return _freeze(value)


class TestRunEvent(_StrictModel):
    framework: _ShortStr | None = None
    command: _TextStr
    passed: bool | None = None
    duration_ms: int | None = Field(default=None, ge=0, le=315_576_000_000)
    summary: _TextStr | None = None

    @field_validator("duration_ms", mode="before")
    @classmethod
    def _duration_not_bool(cls, value):
        return _exact_int(value, "duration_ms")

    @field_validator("command", "summary", mode="before")
    @classmethod
    def _prose_clean(cls, value, info):
        return _clean_prose(value, info.field_name)

    @field_validator("framework", mode="before")
    @classmethod
    def _framework_clean(cls, value):
        return _clean_optional_identifier(value, "framework")

    @field_validator("passed", mode="before")
    @classmethod
    def _passed_exact_bool(cls, value):
        # 1/"yes" must not silently record a passing test run.
        if value is not None and type(value) is not bool:
            raise ValueError("passed must be a boolean")
        return value

    @model_validator(mode="after")
    def _verdict_needs_command(self):
        # passed=True/False for an empty command attests a test run
        # nobody can identify or reproduce.
        if self.passed is not None and not self.command.strip():
            raise ValueError(
                "test run with a passed verdict requires a command")
        return self


class ErrorEvent(_StrictModel):
    error_type: _ShortStr
    message: _TextStr | None = None
    stack: _TextStr | None = None
    file: Annotated[str, StringConstraints(max_length=4096)] | None = None
    line: int | None = Field(default=None, ge=0, le=1_000_000_000)

    @field_validator("error_type", mode="before")
    @classmethod
    def _error_type_non_blank(cls, value):
        if _real_isinstance(value, str):
            value = _clean_identifier(value, "error_type")
            if not value:
                raise ValueError("error_type must not be blank")
        return value

    @field_validator("line", mode="before")
    @classmethod
    def _line_not_bool(cls, value):
        return _exact_int(value, "line")

    @field_validator("message", mode="before")
    @classmethod
    def _message_prose(cls, value):
        return _clean_prose(value, "message")

    @field_validator("file", mode="before")
    @classmethod
    def _file_clean(cls, value):
        return _clean_name(value, "file")


class ExperienceIngestRequest(_StrictModel):
    run_id: Annotated[str, StringConstraints(max_length=200)] | None = Field(
        default=None, description="uuid (если есть). Если нет — создадим новый."
    )
    task_type: Annotated[str, StringConstraints(max_length=200)] = Field(default="generic")
    goal: _TextStr | None = None

    project: _NameStr | None = None
    repo: _NameStr | None = None
    branch: _ShortStr | None = None
    commit: _ShortStr | None = None
    stack: dict[str, Any] | None = None
    affected_files: list[Annotated[str, StringConstraints(max_length=4096)]] = Field(
        default_factory=list, max_length=1000
    )

    @field_validator("goal", mode="before")
    @classmethod
    def _goal_prose(cls, value):
        return _clean_prose(value, "goal")

    @field_validator("run_id", mode="before")
    @classmethod
    def _run_id_clean(cls, value):
        return _clean_optional_identifier(value, "run_id")

    @field_validator("task_type", mode="before")
    @classmethod
    def _task_type_clean(cls, value):
        if _real_isinstance(value, str):
            return _clean_identifier(value, "task_type") or "generic"
        return value

    @field_validator("branch", "commit", "error_type", mode="before")
    @classmethod
    def _optional_ids_clean(cls, value, info):
        return _clean_optional_identifier(value, info.field_name)

    @field_validator("project", "repo", mode="before")
    @classmethod
    def _names_clean(cls, value, info):
        return _clean_name(value, info.field_name)

    @field_validator("affected_files", mode="before")
    @classmethod
    def _affected_files_clean(cls, value):
        # Bounded snapshot; blanks/duplicates kept for writer accounting.
        value = _bounded_iterable(value, "affected_files", 2000)
        return [_clean_name(item, "affected_files") for item in value] \
            if _real_isinstance(value, (list, tuple)) else value

    @field_validator("stack", mode="before")
    @classmethod
    def redact_stack_secrets(cls, value):
        if _real_isinstance(value, dict):
            if dict.__len__(value) > 256:
                raise ValueError("stack must have at most 256 entries")
            # Bound before redaction: one 5M-char stack value spent ~65s
            # in redaction regexes; the model also owns the copy.
            value = _plain_data(value, "stack", max_nodes=10_000, max_depth=32,
                                max_str=65_536, max_total_str=262_144)
        return redact_value(value)

    started_at: datetime | None = None
    ended_at: datetime | None = None
    status: Status = "success"
    error_type: _ShortStr | None = None
    # Documented scale: 0.0 (worst) .. 1.0 (best); outside is rejected,
    # never clamped or coerced from a string.
    quality_score: float | None = Field(default=None, allow_inf_nan=False, ge=0.0, le=1.0)
    duration_ms: int | None = Field(default=None, ge=0, le=315_576_000_000)

    tool_calls: list[ToolCallEvent] = Field(default_factory=list, max_length=1000)
    test_runs: list[TestRunEvent] = Field(default_factory=list, max_length=500)
    errors: list[ErrorEvent] = Field(default_factory=list, max_length=500)
    provenance: ExperienceProvenance | None = None

    @field_validator("quality_score", "duration_ms", mode="before")
    @classmethod
    def _numbers_not_bool(cls, value, info):
        if info.field_name == "duration_ms":
            return _exact_int(value, info.field_name)
        value = _reject_bool(value, info.field_name)
        if value is not None and type(value) not in (int, float):
            raise ValueError(f"{info.field_name} must be a number")
        return value

    @field_validator("tool_calls", "test_runs", "errors", mode="before")
    @classmethod
    def _children_bounded(cls, value, info):
        # Endless/oversized child lists must refuse before pydantic
        # iterates them item by item.
        caps = {"tool_calls": 2000, "test_runs": 1000, "errors": 1000}
        value = _bounded_iterable(value, info.field_name, caps[info.field_name])
        if _real_isinstance(value, (list, tuple)):
            for item in _bounded_list(value, info.field_name,
                                      caps[info.field_name]):
                _refuse_class_hook(item, info.field_name)
        return value

    @model_validator(mode="after")
    def _ended_not_before_started(self):
        # A foreign tzinfo can lie in utcoffset() (inverting the order
        # check) or raise raw errors out of validation; only the exact
        # stdlib timezone/ZoneInfo implementations are trusted, as
        # elsewhere (a subclass can override utcoffset, a __class__
        # spoof attested as timezone, a hostile __class__ raised
        # verbatim). Components are read via the base descriptors and
        # the record keeps a plain datetime: a datetime subclass
        # tzinfo/year property raised out of validation, and downstream
        # readers must not re-run caller hooks on a validated stamp.
        plain_stamps = {}
        for name in ("started_at", "ended_at"):
            stamp = getattr(self, name)
            if stamp is None:
                continue
            tz = datetime.tzinfo.__get__(stamp)
            if tz is not None and type(tz) not in (timezone, ZoneInfo):
                raise ValueError("timestamps must use a standard timezone")
            plain = datetime(
                datetime.year.__get__(stamp), datetime.month.__get__(stamp),
                datetime.day.__get__(stamp), datetime.hour.__get__(stamp),
                datetime.minute.__get__(stamp),
                datetime.second.__get__(stamp),
                datetime.microsecond.__get__(stamp), tzinfo=tz,
                fold=datetime.fold.__get__(stamp))
            plain_stamps[name] = plain
            if type(stamp) is not datetime:
                object.__setattr__(self, name, plain)
        if self.started_at is not None and self.ended_at is not None:
            started = plain_stamps["started_at"]
            ended = plain_stamps["ended_at"]
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            if ended.tzinfo is None:
                ended = ended.replace(tzinfo=timezone.utc)
            try:
                out_of_order = ended < started
            except Exception:
                raise ValueError("timestamps are not comparable") from None
            if out_of_order:
                raise ValueError("ended_at must not be before started_at")
        return self

    @field_validator(
        "stack", "affected_files", "tool_calls", "test_runs", "errors",
        mode="after",
    )
    @classmethod
    def _containers_frozen(cls, value):
        # Pydantic hands back plain list/dict copies; freeze deep so
        # post-validation mutation cannot re-enter a secret into the
        # redacted stack or append past the child caps.
        return _freeze(value)

    @model_validator(mode="after")
    def _success_must_not_contradict_children(self):
        # status="success" beside a failed tool/test or recorded
        # errors is a dishonest record retrieval later trusts as an
        # observed success; recovered failures are "partial".
        if self.status == "success":
            if any(call.exit_code not in (None, 0)
                   for call in self.tool_calls):
                raise ValueError(
                    "status success contradicts a tool call with "
                    "non-zero exit_code")
            if any(run.passed is False for run in self.test_runs):
                raise ValueError(
                    "status success contradicts a failed test run")
            if self.errors or self.error_type is not None:
                raise ValueError(
                    "status success contradicts recorded errors")
        return self

    @model_validator(mode="after")
    def _total_text_bounded(self):
        # Per-field caps alone allowed 1000 tool calls x 100k stdout
        # (100M chars) in one request; the writer persists only a capped
        # prefix, so refuse absurd totals honestly instead of holding them.
        # args/stack/affected_files count too: 200 calls x 90k of args
        # text (18M, ceiling ~1B at 1000 calls) walked past this budget
        # while stdout was counted (probed 2026-12-16). Numeric/bool
        # args carry no text and stay free.
        limit = 16_000_000

        def text_len(value) -> int:
            # Iterative with early exit: args is already node-bounded
            # per call, but 1000 calls must not be walked whole once
            # the budget is blown.
            total = 0
            pending = [value]
            while pending:
                item = pending.pop()
                if _real_isinstance(item, str):
                    total += str.__len__(item)
                    if total > limit:
                        return total
                elif _real_isinstance(item, dict):
                    for key in dict.keys(item):
                        pending.append(key)
                        pending.append(dict.__getitem__(item, key))
                elif _real_isinstance(item, (list, tuple, set, frozenset)):
                    base = next(
                        cls for cls in (list, tuple, frozenset, set)
                        if _real_isinstance(item, cls))
                    pending.extend(base.__iter__(item))
            return total

        total = len(self.goal or "") + text_len(self.stack) \
            + sum(len(name) for name in self.affected_files)
        for call in self.tool_calls:
            total += len(call.tool) + len(call.command or "") \
                + len(call.stdout or "") + len(call.stderr or "") \
                + text_len(call.args)
            if total > limit:
                raise ValueError("experience payload text is too large")
        for run in self.test_runs:
            total += len(run.command) + len(run.summary or "")
        for error in self.errors:
            total += len(error.message or "") + len(error.stack or "")
        if total > limit:
            raise ValueError("experience payload text is too large")
        return self


class ExperienceQuery(_StrictModel):
    task_type: _ShortStr | None = None
    context_hash: _ShortStr | None = None
    limit: int = Field(default=5, ge=1, le=100)

    @field_validator("task_type", "context_hash", mode="before")
    @classmethod
    def _ids_clean(cls, value, info):
        return _clean_optional_identifier(value, info.field_name)

    @field_validator("limit", mode="before")
    @classmethod
    def _limit_strict(cls, value):
        # True/"5" must not silently become a page size.
        if type(value) is not int:
            raise ValueError("limit must be an int")
        return value


class ExperienceResult(_StrictModel):
    items: list[dict[str, Any]] = Field(max_length=1000)

    @field_validator("items", mode="before")
    @classmethod
    def _items_owned(cls, value):
        # Bounded plain copy before the 1000-item field cap is checked:
        # deepcopy ran over 100k items first, and a 5000-deep item crashed
        # with a raw RecursionError instead of a validation refusal.
        # Mutating the caller's dicts afterwards still cannot rewrite a
        # result that was already handed out.
        value = _bounded_iterable(value, "items", 1000)
        if _real_isinstance(value, (list, tuple)):
            items = _bounded_list(value, "items", 1000)
            return _plain_data(items, "items", max_nodes=200_000, max_depth=64,
                               max_str=1_000_000, max_total_str=16_000_000)
        return value

    @field_validator("items", mode="after")
    @classmethod
    def _items_frozen(cls, value):
        return _freeze(value)
