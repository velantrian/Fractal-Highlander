"""Hostile __class__ on experience/retrieval surfaces (2026-12-17).

isinstance consults __class__, so a hostile property raising
RuntimeError/KeyboardInterrupt/SystemExit escaped verbatim with its
secret from tool constraints, recorded tools, patterns, driver rows
and page containers (probe 113/192), and a fake __class__ == str/list/
tuple/dict/set passed classification then crashed base-class reads
with a raw descriptor TypeError. Classification is now by real type
(_is_real, mirror of core.text_utils) and provider container/iterator
reads fail closed; honest inputs are unchanged.
"""

import pytest

from experience import retrieval as r

SECRET = "SECRET_TEST_0845"
EXCEPTIONS = [RuntimeError, KeyboardInterrupt, SystemExit]


def _hostile(exc_type):
    class Hostile:
        @property
        def __class__(self):
            raise exc_type(SECRET)

    return Hostile()


def _fake(cls):
    class Fake:
        @property
        def __class__(self):
            return cls

    return Fake()


def _surface(name, value):
    return {
        "plain_bounded": lambda: r._plain_bounded(value, 10),
        "clean_tool_name": lambda: r._clean_tool_name(value),
        "normalized_container": lambda: r._normalized_names(value),
        "normalized_item": lambda: r._normalized_names([value]),
        "filter_text": lambda: r._filter_text(value, "task_type"),
        "recorded_raw": lambda: r._recorded_required_tools({"tools": value}),
        "recorded_item": lambda: r._recorded_required_tools(
            {"tools": [value]}),
        "assess_pattern": lambda: r.assess_pattern_applicability(value),
        "filter_container": lambda: r.filter_success_patterns_for_environment(
            value),
        "filter_item": lambda: r.filter_success_patterns_for_environment(
            [value]),
        "filter_key": lambda: r.filter_success_patterns_for_environment(
            [{value: 1}]),
        "bounded_row": lambda: r._bounded_row(value),
        "bounded_value": lambda: r._bounded_row({"goal": value}),
        "bounded_list_item": lambda: r._bounded_row({"tools": [value]}),
        "clean_records": lambda: r._clean_records([value], 10),
        "rows_records": lambda: r._rows(
            type("R", (), {"records": value})()),
        "fingerprint": lambda: r._raw_page_fingerprint([{"run_id": value}]),
        "run_id_key": lambda: r._run_id_key({"run_id": value}),
    }[name]()


SURFACES = [
    "plain_bounded", "clean_tool_name", "normalized_container",
    "normalized_item", "filter_text", "recorded_raw", "recorded_item",
    "assess_pattern", "filter_container", "filter_item", "filter_key",
    "bounded_row", "bounded_value", "bounded_list_item", "clean_records",
    "rows_records", "fingerprint", "run_id_key",
]


@pytest.mark.parametrize("exc_type", EXCEPTIONS)
@pytest.mark.parametrize("surface", SURFACES)
def test_hostile_class_never_leaks_secret(exc_type, surface):
    try:
        _surface(surface, _hostile(exc_type))
    except BaseException as exc:  # noqa: BLE001 - asserting clean failure
        assert SECRET not in str(exc)
        assert not isinstance(exc, (KeyboardInterrupt, SystemExit))


@pytest.mark.parametrize("cls", [str, list, tuple, dict, set])
@pytest.mark.parametrize("surface", SURFACES)
def test_fake_class_spoof_fails_clean(cls, surface):
    try:
        _surface(surface, _fake(cls))
    except BaseException as exc:  # noqa: BLE001 - asserting clean failure
        assert SECRET not in str(exc)
        assert "descriptor" not in str(exc)
        assert not isinstance(exc, (KeyboardInterrupt, SystemExit))


def _dying_iterator(exc_type):
    class Dying:
        def __iter__(self):
            return self

        def __next__(self):
            raise exc_type(SECRET)

    return Dying()


@pytest.mark.parametrize("exc_type", EXCEPTIONS)
def test_hostile_iterators_and_records_property_fail_closed(exc_type):
    with pytest.raises(TypeError) as caught:
        r._normalized_names(_dying_iterator(exc_type))
    assert SECRET not in str(caught.value)

    with pytest.raises(TypeError) as caught:
        r.filter_success_patterns_for_environment(_dying_iterator(exc_type))
    assert SECRET not in str(caught.value)

    # Recorded provenance dying mid-stream is unknown, never applicable.
    assert r._recorded_required_tools(
        {"tools": _dying_iterator(exc_type)}) == (set(), False)
    assessment = r.assess_pattern_applicability(
        {"tools": _dying_iterator(exc_type)}, forbidden_tools=["shell"])
    assert assessment["applicable"] is False
    assert assessment["tool_requirement_known"] is False

    class BadResult:
        @property
        def records(self):
            raise exc_type(SECRET)

    assert r._rows(BadResult()) == []
    assert r._rows(type("R", (), {"records": _dying_iterator(exc_type)})()) \
        == []


def test_honest_paths_unchanged():
    assert r._plain_bounded("git", 10) == "git"
    assert r._normalized_names(["Git", " shell "]) == {"git", "shell"}
    assert r._normalized_names("git") == {"git"}
    assert r.assess_pattern_applicability(
        {"tools": ["git"]}, available_tools=["git"])["applicable"] is True
    assert r.assess_pattern_applicability(
        {"tools": ["shell"]}, forbidden_tools=["shell"])["applicable"] \
        is False
    rows = r.filter_success_patterns_for_environment(
        [{"tools": ["git"], "goal": "x", "applicability": "forged"}],
        available_tools=["git"])
    assert len(rows) == 1
    assert rows[0]["applicability"]["applicable"] is True
    assert r._bounded_row(
        {"run_id": "r1", "goal": "g", "tools": ["git"]}) == \
        {"run_id": "r1", "goal": "g", "tools": ["git"]}
    assert r._rows(type("R", (), {"records": [{"run_id": "r1"}]})()) == \
        [{"run_id": "r1"}]

    class ToolName(str):
        pass

    class Pattern(dict):
        pass

    # Honest subclasses still pass and are read by stored content.
    assert r._normalized_names([ToolName("git")]) == {"git"}
    assert r.assess_pattern_applicability(
        Pattern(tools=["git"]), available_tools=["git"])["applicable"] \
        is True
