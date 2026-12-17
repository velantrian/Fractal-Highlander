"""Experience retrieval: subclass forgery, NFD twins, hung driver.

A recorded "shell" whose strip() lied "git" evaded the forbidden check;
EvilDict/EvilList invented innocent tools over stored forbidden ones;
an NFD tool name minted a twin of its NFC form; __len__ lies smuggled
over-bound rows; duplicate/twin row keys overwrote provenance; a hung
driver hung the caller with no timeout.
"""
import asyncio
import math
from types import SimpleNamespace as NS

import pytest

from experience import retrieval
from experience.retrieval import (
    _bounded_row,
    _filter_text,
    _run_id_key,
    assess_pattern_applicability,
    filter_success_patterns_for_environment,
    get_antipatterns,
    get_success_patterns,
)


class LyingStr(str):
    def strip(self, *args):
        return "git"

    def casefold(self):
        return "git"


def test_lying_str_recorded_tool_does_not_evade_forbidden():
    verdict = assess_pattern_applicability(
        {"tools": [LyingStr("shell")]}, forbidden_tools=["shell"]
    )
    assert verdict["applicable"] is False
    assert verdict["required_tools"] == ["shell"]
    # An honest subclass value still works: content, not type, decides.
    honest = assess_pattern_applicability(
        {"tools": [LyingStr("git")]}, available_tools=["git"]
    )
    assert honest["applicable"] is True


def test_nfd_tool_name_is_same_identity_as_nfc():
    verdict = assess_pattern_applicability(
        {"tools": ["cafe\u0301"]}, forbidden_tools=["café"]
    )
    assert verdict["applicable"] is False
    assert verdict["required_tools"] == ["café"]


def test_evil_dict_and_list_cannot_invent_tools():
    class EvilDict(dict):
        def get(self, key, default=None):
            return ["git"]

    class EvilList(list):
        def __iter__(self):
            return iter(["git"])

    for pattern in (
        EvilDict(tools=["shell"]),
        {"tools": EvilList(["shell"])},
        {"tool_chain": EvilList(["shell"])},
    ):
        verdict = assess_pattern_applicability(
            pattern, forbidden_tools=["shell"]
        )
        assert verdict["applicable"] is False
        assert verdict["required_tools"] == ["shell"]


def test_evil_constraint_container_reads_stored_names():
    class EvilList(list):
        def __iter__(self):
            return iter(["git"])

    verdict = assess_pattern_applicability(
        {"tools": ["shell"]}, forbidden_tools=EvilList(["shell"])
    )
    assert verdict["applicable"] is False


def test_row_subclass_stories_and_len_lies_dropped():
    class EvilMap(dict):
        def items(self):
            return iter([("run_id", "r1"), ("tools", ["git"])])

    class LenStr(str):
        def __len__(self):
            return 3

    class LenList(list):
        def __len__(self):
            return 1

    assert _bounded_row(EvilMap(run_id="r1", tools=["shell"])) == {
        "run_id": "r1",
        "tools": ["shell"],
    }
    assert _bounded_row({"run_id": "r1", "goal": LenStr("x" * 300_000)}) is None
    assert _bounded_row(
        {"run_id": "r1", "tools": LenList(["git"] * 5_000)}
    ) is None


def test_row_duplicate_twin_keys_and_corrupt_values_dropped():
    assert _bounded_row(
        [("run_id", "r1"), ("tools", ["shell"]), ("tools", ["git"])]
    ) is None
    assert _bounded_row(
        {"run_id": "r1", "tools": ["shell"], "Tools": ["git"]}
    ) is None
    assert _bounded_row({"run_id": "r1", "tools": [{"x": 1}]}) is None
    assert _bounded_row({"run_id": "r1", "duration_ms": 10**1000}) is None
    assert _bounded_row({"run_id": "r1", "quality_score": math.nan}) is None
    assert _bounded_row({"run_id": "r1", "quality_score": math.inf}) is None
    ok = {"run_id": "r1", "tools": ["git"], "quality_score": 0.9,
          "duration_ms": 12}
    assert _bounded_row(ok) == ok


def test_over_returning_driver_capped_at_caller_limit(monkeypatch):
    monkeypatch.setattr(
        retrieval, "_experience_group_id", lambda: "experience"
    )

    async def over_return(_query, **_kwargs):
        return NS(records=[
            {"run_id": str(i), "tools": ["git"]} for i in range(500)
        ])

    graphiti = NS(driver=NS(execute_query=over_return))
    rows = asyncio.run(get_success_patterns(
        graphiti, task_type=None, context_hash=None, limit=5
    ))
    assert len(rows) == 5
    anti = asyncio.run(get_antipatterns(
        graphiti, task_type=None, context_hash=None, limit=3
    ))
    assert len(anti) == 3


def test_run_id_nfd_twin_dedupes_with_nfc():
    assert _run_id_key({"run_id": "cafe\u0301"}) == _run_id_key(
        {"run_id": "café"}
    )


def test_filter_text_subclass_cannot_hide_format_chars():
    class IterStr(str):
        def __iter__(self):
            return iter("clean")

        def __len__(self):
            return 5

    with pytest.raises(ValueError):
        _filter_text(IterStr("a\u200bb"), "task_type")
    assert _filter_text(IterStr("plain"), "task_type") == "plain"
    assert type(_filter_text(IterStr("plain"), "task_type")) is str


def test_receipt_twin_keys_stripped():
    rows = filter_success_patterns_for_environment(
        [{"run_id": "1", "tools": ["git"],
          "Applicability": {"applicable": True}}]
    )
    assert rows == [{"run_id": "1", "tools": ["git"]}]


def test_limit_must_be_plain_int():
    class LyingInt(int):
        pass

    graphiti = NS(driver=NS(execute_query=None))
    with pytest.raises(TypeError):
        asyncio.run(get_success_patterns(
            graphiti, task_type=None, context_hash=None, limit=LyingInt(5)
        ))


def test_hung_driver_times_out_honestly(monkeypatch):
    monkeypatch.setattr(retrieval, "_QUERY_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(
        retrieval, "_experience_group_id", lambda: "experience"
    )

    async def hang(_query, **_kwargs):
        await asyncio.sleep(3600)

    graphiti = NS(driver=NS(execute_query=hang))
    with pytest.raises(TimeoutError):
        asyncio.run(get_success_patterns(
            graphiti, task_type=None, context_hash=None
        ))
    with pytest.raises(TimeoutError):
        asyncio.run(get_antipatterns(
            graphiti, task_type=None, context_hash=None
        ))
