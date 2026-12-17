"""Read-side invisible twins in experience retrieval (2026-12-15).

The writer (experience.models) refuses blank glyphs / Co / Cn, but the
read side only knew Cc/Cf/Cs/Zl/Zp: a recorded "shell\\u2800" evaded a
forbidden "shell", invisible-only filters/run_ids attested phantom
identity, and a twin "applicability\\u2800" receipt rode through.
"""
import pytest

from experience.retrieval import (
    _bounded_row,
    _clean_tool_name,
    _filter_text,
    _run_id_key,
    _strip_receipt,
    assess_pattern_applicability,
)

BLANKS = ["\u2800", "\u115f", "\u1160", "\u17b4", "\ufffc", "\u3164", "\ue000", "\ufffe"]


@pytest.mark.parametrize("blank", BLANKS)
def test_tool_name_invisible_twin_refused(blank):
    assert _clean_tool_name(f"git{blank}") is None
    assert _clean_tool_name(blank) is None


@pytest.mark.parametrize("blank", BLANKS)
def test_forbidden_tool_cannot_be_evaded_by_twin(blank):
    result = assess_pattern_applicability(
        {"tools": [f"shell{blank}"]}, forbidden_tools=["shell"]
    )
    assert result["applicable"] is False  # dirty provenance fails closed


def test_tool_name_visible_kept():
    assert _clean_tool_name("git") == "git"
    assert _clean_tool_name("café") == "café"
    assert _clean_tool_name("гит") == "гит"
    assert _clean_tool_name("...") is None
    assert _clean_tool_name("\u0301") is None  # combining only


@pytest.mark.parametrize("blank", BLANKS)
def test_filter_invisible_refused(blank):
    with pytest.raises(ValueError):
        _filter_text(f"coding{blank}", "task_type")
    with pytest.raises(ValueError):
        _filter_text(blank, "task_type")


def test_filter_visible_kept():
    assert _filter_text("coding", "task_type") == "coding"
    assert _filter_text(None, "task_type") is None
    with pytest.raises(ValueError):
        _filter_text("\u0301", "task_type")


@pytest.mark.parametrize("blank", BLANKS)
def test_run_id_twin_dedupes_to_honest(blank):
    assert _run_id_key({"run_id": f"run1{blank}"}) == _run_id_key({"run_id": "run1"})
    assert _run_id_key({"run_id": blank}) is None


def test_run_id_punctuation_only_no_identity():
    assert _run_id_key({"run_id": "..."}) is None
    assert _run_id_key({"run_id": "run-1"}) == "run-1"


@pytest.mark.parametrize("blank", BLANKS)
def test_receipt_twin_stripped(blank):
    row = {f"applicability{blank}": {"applicable": True}, "goal": "x"}
    _strip_receipt(row)
    assert row == {"goal": "x"}


def test_row_twin_key_dropped_and_phantom_goal_blanked():
    assert _bounded_row({"tools": ["shell"], "tools\u2800": ["git"]}) is None
    row = _bounded_row({"run_id": "r1", "goal": "\u2800", "tools": ["\u2800"]})
    assert row == {"run_id": "r1", "goal": "", "tools": [""]}
    ok = {"run_id": "r1", "goal": "сделать café ☕", "tools": ["git"]}
    assert _bounded_row(ok) == ok
