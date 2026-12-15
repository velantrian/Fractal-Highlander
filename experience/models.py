from __future__ import annotations

import unicodedata
from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator,
)

from core.text_utils import is_mixed_script_identifier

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


def _reject_bool(value: Any, field: str) -> Any:
    # bool is an int subclass: True must not silently become exit_code=1,
    # duration_ms=1 or quality_score=1.0 in recorded experience.
    if isinstance(value, bool):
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


_INVISIBLE = ("Cc", "Cf", "Cs", "Zl", "Zp")


def _refuse_invisible(value: str, field: str) -> str:
    if any(unicodedata.category(ch) in _INVISIBLE for ch in value):
        raise ValueError(f"{field} must not contain control or invisible characters")
    return value


def _bounded_list(value: Any, field: str, max_scan: int) -> Any:
    """Snapshot a list/tuple by index, refusing endless/oversized scans.

    A list subclass with a lying __iter__ hung tag cleaning forever, and
    the field max_length is only checked after before-validators ran.
    Non-list values pass through for pydantic to judge.
    """
    if isinstance(value, list):
        count = list.__len__(value)
        if count > max_scan:
            raise ValueError(f"{field} has too many items")
        return [list.__getitem__(value, i) for i in range(count)]
    if isinstance(value, tuple):
        count = tuple.__len__(value)
        if count > max_scan:
            raise ValueError(f"{field} has too many items")
        return [tuple.__getitem__(value, i) for i in range(count)]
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
    Cycles become "[CYCLE]" (the redaction layer's existing marker);
    non-container objects pass through unchanged.
    """
    if _budget is None:
        _budget = [max_nodes, max_total_str]
    _budget[0] -= 1
    if _budget[0] < 0:
        raise ValueError(f"{field} has too many entries")
    if isinstance(value, str):
        plain = _plain_str(value, field, max_str)
        _budget[1] -= len(plain)
        if _budget[1] < 0:
            raise ValueError(f"{field} text is too large")
        return plain
    if isinstance(value, bool) or value is None or isinstance(value, float):
        return value
    if isinstance(value, int):
        if not -(10**100) < value < 10**100:
            raise ValueError(f"{field} integer is too large")
        return int.__int__(value)
    if isinstance(value, (dict, list, tuple, set, frozenset)):
        if _depth >= max_depth:
            raise ValueError(f"{field} is nested too deeply")
        if id(value) in _ancestors:
            return "[CYCLE]"
        ancestors = _ancestors | {id(value)}
        kwargs = dict(max_nodes=max_nodes, max_depth=max_depth, max_str=max_str,
                      max_total_str=max_total_str, _depth=_depth + 1,
                      _budget=_budget, _ancestors=ancestors)
        if isinstance(value, dict):
            if dict.__len__(value) > max_nodes:
                raise ValueError(f"{field} has too many entries")
            return {
                _plain_data(key, field, **kwargs):
                    _plain_data(dict.__getitem__(value, key), field, **kwargs)
                for key in dict.keys(value)
            }
        if isinstance(value, (set, frozenset)):
            if type(value) not in (set, frozenset):
                return value
            if len(value) > max_nodes:
                raise ValueError(f"{field} has too many entries")
            items = [_plain_data(item, field, **kwargs) for item in value]
            return type(value)(items)
        items = _bounded_list(value, field, max_nodes)
        copied = [_plain_data(item, field, **kwargs) for item in items]
        return tuple(copied) if isinstance(value, tuple) else copied
    return value


# Strict boundary shared by every experience model: a misspelled field is a
# caller bug, not data to silently drop (statuz="failure" must not record a
# success), and assignment after construction re-validates, so a validated
# request cannot be mutated into status="hacked"/quality_score=nan.
_STRICT = ConfigDict(extra="forbid", validate_assignment=True)


def _clean_identifier(value: Any, field: str) -> Any:
    """Strip an identifier and refuse invisible/control characters.

    run_id/task_type/tool/trace ids are keys and log material: a bidi or
    newline-bearing value would forge a visual twin of another run/tool.
    Free text fields (goal, command, stdout) are not identifiers and keep
    their content; the writer redacts and caps them.
    """
    if isinstance(value, str):
        # Plain rebuild first (subclass strip() forged "owner"), raw cap
        # before stripping, NFC so an NFD twin is the same identifier,
        # Zl/Zp refused like Cc/Cf/Cs (they forge log lines visually).
        value = _plain_str(value, field, 8192).strip()
        value = unicodedata.normalize("NFC", value)
        _refuse_invisible(value, field)
        if is_mixed_script_identifier(value):
            raise ValueError(f"{field} must not mix Cyrillic and Latin letters")
    return value


def _clean_name(value: Any, field: str) -> Any:
    """Plain, NFC, invisible-free name/path; blanks and spacing kept.

    project/repo/file/affected_files are not stripped or deduped here:
    the writer owns blank/duplicate accounting and secret redaction.
    Only forgery material (subclass hooks, bidi/Zl/Zp/control) is refused.
    """
    if isinstance(value, str):
        value = unicodedata.normalize("NFC", _plain_str(value, field, 16384))
        _refuse_invisible(value, field)
    return value


def _clean_optional_identifier(value: Any, field: str) -> Any:
    value = _clean_identifier(value, field)
    return value or None if isinstance(value, str) else value


def _clean_tag_list(value: Any, field: str) -> Any:
    if isinstance(value, (list, tuple)):
        # Bounded index snapshot + set dedupe: 20k tags took 4.7s in the
        # old O(n^2) `not in cleaned` scan before the 64-item field cap
        # was ever checked; an endless list subclass hung forever.
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in _bounded_list(value, field, 1024):
            item = _clean_identifier(item, field)
            if isinstance(item, str) and item and item not in seen:
                seen.add(item)
                cleaned.append(item)
        return cleaned
    return value


class ToolCallProvenance(BaseModel):
    model_config = _STRICT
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


class ExperienceProvenance(BaseModel):
    model_config = _STRICT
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


class ToolCallEvent(BaseModel):
    model_config = _STRICT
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
        if isinstance(value, str):
            value = _clean_identifier(value, "tool")
            if not value:
                raise ValueError("tool must not be blank")
        return value

    @field_validator("exit_code", "duration_ms", mode="before")
    @classmethod
    def _numbers_not_bool(cls, value, info):
        return _exact_int(value, info.field_name)

    @field_validator("args", mode="before")
    @classmethod
    def _args_owned_bounded(cls, value):
        if isinstance(value, dict):
            return _plain_data(value, "args", max_nodes=10_000, max_depth=32,
                               max_str=100_000, max_total_str=1_000_000)
        return value


class TestRunEvent(BaseModel):
    model_config = _STRICT
    framework: _ShortStr | None = None
    command: _TextStr
    passed: bool | None = None
    duration_ms: int | None = Field(default=None, ge=0, le=315_576_000_000)
    summary: _TextStr | None = None

    @field_validator("duration_ms", mode="before")
    @classmethod
    def _duration_not_bool(cls, value):
        return _exact_int(value, "duration_ms")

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


class ErrorEvent(BaseModel):
    model_config = _STRICT
    error_type: _ShortStr
    message: _TextStr | None = None
    stack: _TextStr | None = None
    file: Annotated[str, StringConstraints(max_length=4096)] | None = None
    line: int | None = Field(default=None, ge=0, le=1_000_000_000)

    @field_validator("error_type", mode="before")
    @classmethod
    def _error_type_non_blank(cls, value):
        if isinstance(value, str):
            value = _clean_identifier(value, "error_type")
            if not value:
                raise ValueError("error_type must not be blank")
        return value

    @field_validator("line", mode="before")
    @classmethod
    def _line_not_bool(cls, value):
        return _exact_int(value, "line")

    @field_validator("file", mode="before")
    @classmethod
    def _file_clean(cls, value):
        return _clean_name(value, "file")


class ExperienceIngestRequest(BaseModel):
    model_config = _STRICT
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

    @field_validator("run_id", mode="before")
    @classmethod
    def _run_id_clean(cls, value):
        return _clean_optional_identifier(value, "run_id")

    @field_validator("task_type", mode="before")
    @classmethod
    def _task_type_clean(cls, value):
        if isinstance(value, str):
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
        return [_clean_name(item, "affected_files")
                for item in _bounded_list(value, "affected_files", 2000)] \
            if isinstance(value, (list, tuple)) else value

    @field_validator("stack", mode="before")
    @classmethod
    def redact_stack_secrets(cls, value):
        if isinstance(value, dict):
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
        return _bounded_list(value, info.field_name, caps[info.field_name])

    @model_validator(mode="after")
    def _ended_not_before_started(self):
        if self.started_at is not None and self.ended_at is not None:
            started = self.started_at
            ended = self.ended_at
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            if ended.tzinfo is None:
                ended = ended.replace(tzinfo=timezone.utc)
            if ended < started:
                raise ValueError("ended_at must not be before started_at")
        return self

    @model_validator(mode="after")
    def _total_text_bounded(self):
        # Per-field caps alone allowed 1000 tool calls x 100k stdout
        # (100M chars) in one request; the writer persists only a capped
        # prefix, so refuse absurd totals honestly instead of holding them.
        total = len(self.goal or "")
        for call in self.tool_calls:
            total += len(call.command or "") + len(call.stdout or "") \
                + len(call.stderr or "")
        for run in self.test_runs:
            total += len(run.command) + len(run.summary or "")
        for error in self.errors:
            total += len(error.message or "") + len(error.stack or "")
        if total > 16_000_000:
            raise ValueError("experience payload text is too large")
        return self


class ExperienceQuery(BaseModel):
    model_config = _STRICT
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


class ExperienceResult(BaseModel):
    model_config = _STRICT
    items: list[dict[str, Any]] = Field(max_length=1000)

    @field_validator("items", mode="before")
    @classmethod
    def _items_owned(cls, value):
        # Bounded plain copy before the 1000-item field cap is checked:
        # deepcopy ran over 100k items first, and a 5000-deep item crashed
        # with a raw RecursionError instead of a validation refusal.
        # Mutating the caller's dicts afterwards still cannot rewrite a
        # result that was already handed out.
        if isinstance(value, (list, tuple)):
            items = _bounded_list(value, "items", 1000)
            return _plain_data(items, "items", max_nodes=200_000, max_depth=64,
                               max_str=1_000_000, max_total_str=16_000_000)
        return value
