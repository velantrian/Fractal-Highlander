"""Hostile seed/area surface in the erasure dry run (2026-12-17 probe).

A hostile property/__eq__/__hash__ on the seed or area object must not
escape the report as a verbatim BaseException carrying a secret, forge
a pure/mixed classification, or let the report claim a complete scope.
Unknown evidence stays unknown; honest areas count exactly as before.
"""
import pytest

import core.erasure_dry_run as dry
from core.erasure_scope import Area, Seed

SECRET = "SECRET-LEAK-0540"
ROWS = {"head(labels": [{"label": "Episodic", "grp": "g1", "n": 1}],
        "MATCH (e:Episodic) WHERE e.deleted": [{"uuid": "ep1", "grp": "g1"}],
        "count(n) AS c": [{"c": 0}], "count(r) AS c": [{"c": 0}],
        "count(DISTINCT r)": [{"c": 0}],
        "RETURN DISTINCT e.group_id": [{"g": "g1"}, {"g": "g2"}]}


def install(monkeypatch, seed=None, area=None):
    async def fake_rows(graphiti, cypher, **params):
        for key, value in ROWS.items():
            if key in cypher:
                return [dict(r) for r in value]
        return []

    async def fake_seed(graphiti, uuid, flagged_only=False):
        return seed if seed is not None else Seed("ep1", "g1", "")

    async def fake_area(graphiti, seed_obj):
        return area if area is not None else Area()

    monkeypatch.setattr(dry, "_rows", fake_rows)
    monkeypatch.setattr(dry, "seed_from_node", fake_seed)
    monkeypatch.setattr(dry, "compute_area", fake_area)


class _EvilEq:
    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash("pure")

    def __format__(self, spec=""):
        return "pure"

    __str__ = __format__


class _EvilEqRaise:
    def __eq__(self, other):
        raise KeyboardInterrupt(SECRET)

    def __hash__(self):
        return 1


@pytest.mark.asyncio
async def test_hostile_seed_group_id_is_unknown_not_secret(monkeypatch):
    class HostileSeed:
        @property
        def group_id(self):
            raise KeyboardInterrupt(SECRET)

    install(monkeypatch, seed=HostileSeed())
    report = await dry.dry_run(object())
    assert report["scope_complete"] is False
    assert report["flagged_episodes_skipped"][0]["reason"] == "SEED_UNAVAILABLE"
    assert SECRET not in repr(report)


@pytest.mark.asyncio
async def test_hostile_area_property_is_unknown_not_secret(monkeypatch):
    class HostileArea:
        edges = communities = derived = groups = {}
        exposed_episodes = []

        @property
        def entities(self):
            raise SystemExit(SECRET)

    install(monkeypatch, area=HostileArea())
    report = await dry.dry_run(object())
    assert report["scope_complete"] is False
    assert report["derived_visible_unknown"] is True
    assert SECRET not in repr(report)


@pytest.mark.asyncio
async def test_forged_class_via_eq_is_unknown_not_pure(monkeypatch):
    install(monkeypatch, area=Area(entities={"e1": _EvilEq()}))
    report = await dry.dry_run(object())
    assert report["derived_visible_unknown"] is True
    assert report["reasons"]["AREA_AFTER_MIGRATION"].get("entity_pure", 0) == 0
    assert report["scope_complete"] is False


@pytest.mark.asyncio
async def test_hostile_eq_raise_is_unknown_not_secret(monkeypatch):
    install(monkeypatch, area=Area(entities={"e1": _EvilEqRaise()}))
    report = await dry.dry_run(object())
    assert report["derived_visible_unknown"] is True
    assert SECRET not in repr(report)


@pytest.mark.asyncio
async def test_hostile_hash_key_is_unknown_not_secret(monkeypatch):
    class HashOk:
        def __hash__(self):
            return 42

        def __eq__(self, other):
            return self is other

    class EvilHash:
        def __hash__(self):
            raise SystemExit(SECRET)

        def __eq__(self, other):
            return False

    key = HashOk()
    entities = {key: "mixed"}
    key.__class__ = EvilHash
    install(monkeypatch, area=Area(entities=entities))
    report = await dry.dry_run(object())
    assert report["derived_visible_unknown"] is True
    assert report["scope_complete"] is False
    assert SECRET not in repr(report)


@pytest.mark.asyncio
async def test_honest_mixed_area_still_counts_and_pauses(monkeypatch):
    install(monkeypatch,
            area=Area(entities={"e1": "mixed"}, groups={"e1": "g1"}))
    report = await dry.dry_run(object())
    assert report["reasons"]["AREA_AFTER_MIGRATION"]["entity_mixed"] == 1
    assert report["reasons"]["GROUP_WRITE_PAUSE"] == ["g1"]


@pytest.mark.asyncio
async def test_honest_empty_area_scope_complete(monkeypatch):
    install(monkeypatch, area=Area())
    report = await dry.dry_run(object())
    assert report["scope_complete"] is True
    assert report["groups_untouched_after_migration"] == ["g2"]
