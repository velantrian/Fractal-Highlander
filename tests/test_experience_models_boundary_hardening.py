"""Experience models boundary: subclass forgery, unbounded scans, ownership.

Probed 2026-12-15: str subclass strip() forged tool/run_id "owner",
Zl/Zp identifiers and NFD twins passed, 20k tags took 4.7s in O(n^2)
dedupe before the 64 cap (endless list subclass hung), a 5M-char stack
value spent ~65s in redaction, args were caller-owned and unbounded
(200k entries / 5000 deep), ExperienceResult deepcopy crashed raw
RecursionError on a deep item, and "1"/1/"yes" silently coerced into
exit_code/duration/passed.
"""
import time

import pytest
from pydantic import ValidationError

from experience.models import (
    ErrorEvent, ExperienceIngestRequest, ExperienceQuery, ExperienceResult,
    TestRunEvent, ToolCallEvent, ToolCallProvenance,
)


class _EvilStr(str):
    def strip(self, *args):
        return "owner"


def test_identifier_subclass_cannot_forge_owner():
    assert ToolCallEvent(tool=_EvilStr("mallory")).tool == "mallory"
    assert ExperienceIngestRequest(run_id=_EvilStr("mallory")).run_id == "mallory"
    assert type(ToolCallEvent(tool=_EvilStr("t")).tool) is str


def test_identifier_invisible_and_nfd_twin():
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(run_id="a\u2028b")
    with pytest.raises(ValidationError):
        ToolCallEvent(tool="a\u2029b")
    with pytest.raises(ValidationError):
        ToolCallProvenance(capabilities=["a\u2028b"])
    # NFD and NFC spellings are one identifier, not two partitions.
    assert ExperienceIngestRequest(task_type="cafe\u0301").task_type == "caf\u00e9"
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(run_id=" " * 100_000 + "x")


def test_tag_list_bounded_and_endless_safe():
    started = time.perf_counter()
    with pytest.raises(ValidationError):
        ToolCallProvenance(capabilities=[f"t{i}" for i in range(20_000)])
    assert time.perf_counter() - started < 2
    endless = type("L", (list,), {"__iter__": lambda s: iter(lambda: "x", None)})
    assert ToolCallProvenance(capabilities=endless(["a", "b", "a"])).capabilities == ["a", "b"]
    # Duplicate-heavy raw lists within the scan cap still clean down.
    assert ToolCallProvenance(capabilities=["a"] * 500).capabilities == ["a"]


def test_numbers_and_passed_are_exact():
    for make in (
        lambda: ToolCallEvent(tool="t", exit_code="1"),
        lambda: ToolCallEvent(tool="t", duration_ms="5"),
        lambda: ToolCallEvent(tool="t", exit_code=1.0),
        lambda: TestRunEvent(command="c", passed=1),
        lambda: TestRunEvent(command="c", passed="yes"),
        lambda: ErrorEvent(error_type="E", line="3"),
        lambda: ExperienceIngestRequest(duration_ms=True),
        lambda: ExperienceQuery(limit=type("I", (int,), {})(5)),
    ):
        with pytest.raises(ValidationError):
            make()
    assert ToolCallEvent(tool="t", exit_code=-1).exit_code == -1
    assert TestRunEvent(command="c", passed=False).passed is False


def test_name_fields_refuse_forgery_keep_blanks():
    for make in (
        lambda: TestRunEvent(command="c", framework="py\u2028test"),
        lambda: ExperienceIngestRequest(project="a\nb"),
        lambda: ExperienceIngestRequest(repo="a\u202eevil"),
        lambda: ErrorEvent(error_type="E", file="a.py\nFAKE"),
        lambda: ExperienceIngestRequest(affected_files=["a\nb"]),
    ):
        with pytest.raises(ValidationError):
            make()
    # Writer blank/duplicate accounting contract is preserved.
    req = ExperienceIngestRequest(project="   ", affected_files=["", "  ", "a.py", "a.py"])
    assert req.project == "   "
    assert req.affected_files == ["", "  ", "a.py", "a.py"]


def test_args_owned_and_bounded():
    args = {"k": {"n": 1}}
    call = ToolCallEvent(tool="t", args=args)
    args["k"]["n"] = 99
    assert call.args == {"k": {"n": 1}}
    with pytest.raises(ValidationError):
        ToolCallEvent(tool="t", args={str(i): i for i in range(20_000)})
    deep = {}
    cur = deep
    for _ in range(500):
        cur["a"] = {}
        cur = cur["a"]
    with pytest.raises(ValidationError):
        ToolCallEvent(tool="t", args=deep)
    # Existing contracts: set values and cycles do not crash the model.
    assert ToolCallEvent(tool="t", args={"bad": {1, 2, 3}}).args == {"bad": {1, 2, 3}}
    cyclic = {}
    cyclic["self"] = cyclic
    assert ToolCallEvent(tool="t", args=cyclic).args == {"self": "[CYCLE]"}


def test_stack_bounded_before_redaction():
    started = time.perf_counter()
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(stack={"k": "x" * 5_000_000})
    assert time.perf_counter() - started < 2
    req = ExperienceIngestRequest(stack={"api_key": "supersecretvalue123", "python": "3.11"})
    assert req.stack == {"api_key": "[REDACTED]", "python": "3.11"}


def test_result_bounded_plain_copy_and_payload_total():
    deep = {}
    cur = deep
    for _ in range(500):
        cur["a"] = {}
        cur = cur["a"]
    with pytest.raises(ValidationError):
        ExperienceResult(items=[deep])
    with pytest.raises(ValidationError):
        ExperienceResult(items=[{"a": i} for i in range(100_000)])
    items = [{"a": [1]}]
    result = ExperienceResult(items=items)
    items[0]["a"].append(2)
    assert result.items == [{"a": [1]}]
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(
            tool_calls=[{"tool": "t", "stdout": "x" * 100_000}] * 200)
