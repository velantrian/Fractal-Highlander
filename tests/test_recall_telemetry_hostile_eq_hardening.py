"""Planted hostile module globals must not attest or leak (2026-12-17).

core.recall_telemetry consulted plain module globals directly: an
always-True/raising ``__contains__`` planted in a look-alike registry
refused honest ids or leaked KeyboardInterrupt+secret, huge/tiny
planted caps widened or broke the bounds, raising regex/translate
objects leaked from query_fingerprint/_identity_key, a hostile
constraint registry leaked from ensure_recall_constraints, and a
hostile ``force.__bool__`` leaked on the cached path. The module now
consults only sealed import-time copies (the driver timeout stays a
validated test seam).
"""
import asyncio

import pytest

import core.recall_telemetry as rt

SECRET = "SECRET-LEAK-XYZ"


class _ContainsTrue:
    def __contains__(self, item):
        return True


class _ContainsRaise:
    def __contains__(self, item):
        raise KeyboardInterrupt(SECRET)


class _SubRaise:
    def sub(self, *args, **kwargs):
        raise KeyboardInterrupt(SECRET)


class _GetItemRaise:
    def __getitem__(self, key):
        raise KeyboardInterrupt(SECRET)


class _BoolRaise:
    def __bool__(self):
        raise KeyboardInterrupt(SECRET)


_REGISTRIES = [
    "_INVISIBLE_BLANKS", "_MC_VIRAMAS",
    "IDENTIFIER_PATH_BRACKET_LOOKALIKES", "MODEL_SEPARATOR_BOX_LOOKALIKES",
    "IDENTIFIER_COLON_LOOKALIKES", "IDENTIFIER_SEPARATOR_LOOKALIKES",
    "IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES",
]


@pytest.mark.parametrize("name", _REGISTRIES)
@pytest.mark.parametrize("planted", [_ContainsTrue(), _ContainsRaise()])
def test_planted_registry_honest_id(monkeypatch, name, planted):
    monkeypatch.setattr(rt, name, planted)
    assert rt._clean_id("velan-1", "user_id") == "velan-1"
    with pytest.raises(ValueError):  # sealed invisible blank still refused
        rt._clean_id("velan\u115f", "user_id")


def test_planted_format_mn_fingerprint(monkeypatch):
    monkeypatch.setattr(rt, "FORMAT_MN_GLYPHS", _ContainsRaise())
    assert len(rt.query_fingerprint("привет мир")) == 64


@pytest.mark.parametrize("name,value", [
    ("_MAX_ID_CHARS", 10**9), ("_MAX_ID_CHARS", 1),
    ("_MAX_COUNT", 10**30), ("_MAX_COUNT", 1),
])
def test_planted_caps_do_not_move_bounds(monkeypatch, name, value):
    monkeypatch.setattr(rt, name, value)
    assert rt._clean_id("velan-1", "user_id") == "velan-1"
    with pytest.raises(ValueError):
        rt._clean_id("x" * 300, "user_id")
    assert rt._clean_count(5) == 5
    assert rt._clean_count(10**20) == 0


def test_planted_query_cap(monkeypatch):
    monkeypatch.setattr(rt, "_MAX_QUERY_CHARS", 10**9)
    with pytest.raises(ValueError):
        rt.query_fingerprint("hello " + "x" * 200_001)


@pytest.mark.parametrize("name", ["_SURROGATES", "_FORMAT_CHARS", "_CONTROL_CHARS"])
def test_planted_regex_fingerprint(monkeypatch, name):
    monkeypatch.setattr(rt, name, _SubRaise())
    assert rt.query_fingerprint("Hello World") == rt.query_fingerprint("hello world")


@pytest.mark.parametrize("name", [
    "_IDENTITY_SKELETON", "_IDENTITY_SKELETON_UPPER", "_IDENTITY_SAME_SCRIPT",
])
@pytest.mark.parametrize("planted", [_GetItemRaise(), {}])
def test_planted_translate_twin_still_folds(monkeypatch, name, planted):
    monkeypatch.setattr(rt, name, planted)
    assert rt._identity_key("l1") == rt._identity_key("I1")


@pytest.mark.parametrize("name", [
    "has_identifier_dot_lookalike", "has_non_ascii_decimal_digit",
    "is_mixed_script_identifier",
])
def test_planted_helper_honest_id(monkeypatch, name):
    def boom(*args):
        raise KeyboardInterrupt(SECRET)
    monkeypatch.setattr(rt, name, boom)
    assert rt._clean_id("velan-1", "user_id") == "velan-1"


class _Driver:
    def __init__(self):
        self.calls = 0

    async def execute_query(self, query, **kwargs):
        self.calls += 1
        return type("R", (), {"records": [{"recorded": 2}]})()


class _Graphiti:
    def __init__(self):
        self.driver = _Driver()


def test_planted_constraint_registry_and_force(monkeypatch):
    class Hostile(dict):
        def get(self, key, default=None):
            raise KeyboardInterrupt(SECRET)

        def __len__(self):
            raise KeyboardInterrupt(SECRET)

    monkeypatch.setattr(rt, "_constraint_tasks_by_id", Hostile())
    graphiti = _Graphiti()

    async def run():
        await rt.ensure_recall_constraints(graphiti)
        await rt.ensure_recall_constraints(graphiti, force=_BoolRaise())

    asyncio.run(run())
    assert graphiti.driver.calls == 2  # cached; hostile force is not True


def test_planted_object_uuid_cap(monkeypatch):
    monkeypatch.setattr(rt, "_MAX_OBJECT_UUIDS", 10**9)
    with pytest.raises(ValueError):
        asyncio.run(rt.record_recall(
            _Graphiti(), user_id="u", query="hello world",
            object_uuids=[""] * 1002))
    monkeypatch.setattr(rt, "_MAX_OBJECT_UUIDS", 1)
    out = asyncio.run(rt.record_recall(
        _Graphiti(), user_id="u", query="hello world",
        object_uuids=["obj-1", "obj-2"]))
    assert out["recorded"] == 2


@pytest.mark.parametrize("planted", [
    _BoolRaise(), float("inf"), float("nan"), 10**9, -1, "0.05", True,
])
def test_planted_timeout_validated(monkeypatch, planted):
    monkeypatch.setattr(rt, "_DRIVER_TIMEOUT_SECONDS", planted)
    assert rt._driver_timeout() == 30.0
    monkeypatch.setattr(rt, "_DRIVER_TIMEOUT_SECONDS", 0.05)
    assert rt._driver_timeout() == 0.05  # honest test seam preserved
