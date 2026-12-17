"""Erasure dry-run honesty: duplicates, dirty identity, bounded report.

The dry run is evidence for the owner's migration decision, so a corrupt
or duplicated row must never double-count an area, crash the report, or
let it call a group untouched when the scope is actually unknown.
"""
import pytest

import core.erasure_dry_run as dry
from core.erasure_scope import Area, Seed

BASE = {"head(labels": [{"label": "Episodic", "grp": "g", "n": 1}],
        "count(n) AS c": [{"c": 0}], "count(r) AS c": [{"c": 0}]}


def install(monkeypatch, rows, seed=None, area=None):
    async def fake_rows(graphiti, cypher, **params):
        for key, value in rows.items():
            if key in cypher:
                return [dict(r) for r in value]
        return []

    async def fake_seed(graphiti, uuid, flagged_only=False):
        return seed

    async def fake_area(graphiti, seed_obj):
        return area or Area()

    monkeypatch.setattr(dry, "_rows", fake_rows)
    monkeypatch.setattr(dry, "seed_from_node", fake_seed)
    monkeypatch.setattr(dry, "compute_area", fake_area)


@pytest.mark.asyncio
async def test_duplicate_flagged_uuid_counts_area_once(monkeypatch):
    install(monkeypatch,
            {**BASE, "MATCH (e:Episodic) WHERE e.deleted":
             [{"uuid": "u1", "grp": "g"}, {"uuid": "u1", "grp": "g"}],
             "count(DISTINCT r)": [{"c": 3}]},
            seed=Seed("u1", "g", ""), area=Area(entities={"e1": "pure"}))
    report = await dry.dry_run(object())
    assert report["reasons"]["AREA_AFTER_MIGRATION"]["entity_pure"] == 1
    assert len(report["per_episode"]) == 1
    assert report["flagged_episode_duplicates_ignored"] == 1
    assert report["scope_complete"] is True


@pytest.mark.asyncio
async def test_same_uuid_two_groups_is_identity_conflict(monkeypatch):
    install(monkeypatch,
            {**BASE, "MATCH (e:Episodic) WHERE e.deleted":
             [{"uuid": "u1", "grp": "g"}, {"uuid": "u1", "grp": "h"}],
             "RETURN DISTINCT e.group_id": [{"g": "g"}, {"g": "h"}, {"g": "safe"}]},
            seed=Seed("u1", "g", ""), area=Area(entities={"e1": "pure"}))
    report = await dry.dry_run(object())
    assert report["per_episode"] == []
    assert report["flagged_episodes_skipped"][0]["reason"] == "IDENTITY_CONFLICT"
    assert report["scope_complete"] is False
    assert report["groups_untouched_after_migration"] == ["safe"]


@pytest.mark.asyncio
@pytest.mark.parametrize("grp", [["g"], 7, "g\u200b", " g", "g g", ""])
async def test_dirty_group_identity_skipped_not_crash(monkeypatch, grp):
    install(monkeypatch,
            {**BASE, "MATCH (e:Episodic) WHERE e.deleted": [{"uuid": "u1", "grp": grp}],
             "RETURN DISTINCT e.group_id": [{"g": "g"}]},
            seed=Seed("u1", "g", ""))
    report = await dry.dry_run(object())
    assert report["flagged_episodes_skipped"][0]["reason"] == "IDENTITY_MALFORMED"
    assert report["scope_complete"] is False
    # The unreadable episode could belong to any group: none is proven untouched.
    assert report["groups_untouched_after_migration"] == []


@pytest.mark.asyncio
async def test_empty_visible_count_is_unknown_not_zero(monkeypatch):
    install(monkeypatch,
            {**BASE, "count(n) AS c": [], "count(r) AS c": [],
             "MATCH (e:Episodic) WHERE e.deleted": [{"uuid": "u1", "grp": "g"}]},
            seed=Seed("u1", "g", ""))
    report = await dry.dry_run(object())
    visible = report["per_episode"][0]["derived_objects_visible_today"]
    assert visible == {"entities": None, "edges": None, "derived_episodes": None}
    assert report["derived_visible_unknown"] is True
    assert report["scope_complete"] is False


@pytest.mark.asyncio
async def test_area_failure_skips_episode_not_whole_report(monkeypatch):
    install(monkeypatch,
            {**BASE, "MATCH (e:Episodic) WHERE e.deleted":
             [{"uuid": "u1", "grp": "g"}, {"uuid": "u2", "grp": "g"}]},
            seed=Seed("u1", "g", ""))

    async def boom(graphiti, seed_obj):
        raise RuntimeError("driver exploded")

    monkeypatch.setattr(dry, "compute_area", boom)
    report = await dry.dry_run(object())
    assert [s["reason"] for s in report["flagged_episodes_skipped"]] == ["AREA_UNAVAILABLE"] * 2
    assert report["scope_complete"] is False
    assert "g" in report["groups_scope_unknown"]


@pytest.mark.asyncio
async def test_seedless_tombstones_bounded_with_total(monkeypatch):
    install(monkeypatch,
            {**BASE, "MATCH (t:FractalErasure)":
             [{"uuid": f"t{i}", "grp": "g"} for i in range(5000)]})
    report = await dry.dry_run(object(), details=True, limit=2)
    seedless = report["reasons"]["TOMBSTONE_WITHOUT_SEED"]
    assert seedless["total"] == 5000
    assert len(seedless["tombstones"]) == dry.MAX_REPORT_ROWS
    assert seedless["tombstones_truncated"] is True
    assert len(report["details"]["TOMBSTONE_WITHOUT_SEED"]["objects"]) == 2


@pytest.mark.asyncio
async def test_dirty_aggregate_rows_sanitised(monkeypatch):
    install(monkeypatch,
            {"head(labels": [{"label": "Evil\nFORGED", "grp": "g\u202e", "n": True},
                             {"label": "x" * 100000, "grp": None, "n": -5}],
             "RETURN DISTINCT e.group_id": [{"g": ["x"]}, {"g": "g"}]})
    report = await dry.dry_run(object())
    rows = report["legacy_flagged_objects"]
    # A bidi-bearing group is a look-alike, never cleaned into the real "g".
    assert rows[0] == {"label": "EvilFORGED", "grp": None, "n": 0}
    assert len(rows[1]["label"]) <= 128 and rows[1]["n"] == 0
    assert report["reasons"]["LEGACY_FLAG_NOT_MIGRATED"]["objects_hidden_today"] == 0
    assert report["groups_malformed"] == 1
    assert report["groups_seen"] == ["g"]
    assert report["groups_untouched_after_migration"] == []
