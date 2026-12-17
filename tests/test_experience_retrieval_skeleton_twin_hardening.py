"""Experience retrieval skeleton twins (2026-12-16 probe, HOLES=17+3).

Identity keys here were exact/casefold while context_builder,
search_strategies and dedupe already fold the central skeleton:
twin run_ids ("ep1"/"epl") filled the limit as distinct runs, a
forged "app1icability" receipt rode through, "too1s" sat beside the
honest "tools" key, and a recorded "she11" evaded forbidden "shell".
Folding is dedupe/conflict/forbidden only; available matching and
stored values stay exact, so it can only fail closed.
"""
import pytest

from experience.retrieval import (
    _bounded_row,
    _raw_page_fingerprint,
    _run_id_key,
    _strip_receipt,
    assess_pattern_applicability,
    filter_success_patterns_for_environment,
)


@pytest.mark.parametrize("a,b", [
    ("ep1", "epl"), ("ep1", "epI"), ("epO", "ep0"), ("epo", "ep0"),
    ("ace1", "асе1"), ("run-1", "run-l"), ("tool0", "toolO"),
])
def test_run_id_skeleton_twins_dedupe(a, b):
    assert _run_id_key({"run_id": a}) is not None
    assert _run_id_key({"run_id": a}) == _run_id_key({"run_id": b})


@pytest.mark.parametrize("a,b", [
    ("s5", "ss"), ("z2", "zz"), ("b8", "bb"), ("burn", "bum"),
    ("run-1", "run-2"),
])
def test_run_id_distinct_controls_stay_distinct(a, b):
    assert _run_id_key({"run_id": a}) != _run_id_key({"run_id": b})


@pytest.mark.parametrize("key", [
    "app1icability", "applicabi1ity", "аpplicability", "appIicability",
])
def test_forged_receipt_skeleton_twin_stripped(key):
    row = {key: {"applicable": True}, "goal": "x"}
    _strip_receipt(row)
    assert row == {"goal": "x"}


@pytest.mark.parametrize("twin", ["too1s", "t00ls", "tооls"])
def test_twin_key_beside_honest_tools_refused(twin):
    assert _bounded_row(
        {"run_id": "r1", "tools": ["shell"], twin: ["git"]}) is None
    with pytest.raises(TypeError):
        filter_success_patterns_for_environment(
            [{"run_id": "r1", "tools": ["git"], twin: ["shell"]}])


@pytest.mark.parametrize("recorded,forbidden", [
    ("she11", "shell"), ("g1t", "git"), ("shell", "she11"),
])
def test_forbidden_tool_skeleton_twin_blocked(recorded, forbidden):
    verdict = assess_pattern_applicability(
        {"tools": [recorded]}, forbidden_tools=[forbidden])
    assert verdict["applicable"] is False
    assert verdict["forbidden_tools"] == [recorded]


def test_available_matching_stays_exact():
    # A twin spelling never attests a tool as available.
    verdict = assess_pattern_applicability(
        {"tools": ["t00l"]}, available_tools=["tool"])
    assert verdict["applicable"] is False
    assert verdict["missing_tools"] == ["t00l"]
    honest = assess_pattern_applicability(
        {"tools": ["git"]}, available_tools=["git"],
        forbidden_tools=["shell"])
    assert honest["applicable"] is True


def test_raw_page_fingerprint_sees_twin_respelling_as_same_page():
    assert _raw_page_fingerprint([{"run_id": "ep1"}]) == \
        _raw_page_fingerprint([{"run_id": "epl"}])
    assert _raw_page_fingerprint([{"run_id": "ep1"}]) != \
        _raw_page_fingerprint([{"run_id": "ep2"}])
