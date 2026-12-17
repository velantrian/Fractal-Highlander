"""Erasure dry-run: twin identities, malformed aggregates, inflated counts.

The report is evidence for a migration decision: a look-alike group, a
malformed seedless/unsettled row, or a corrupt count must never let it
claim scope_complete or call a group untouched.
"""
import pytest

import core.erasure_dry_run as dry
from core.erasure_scope import Area, Seed

GROUPS = {"RETURN DISTINCT e.group_id": [{"g": "g"}, {"g": "safe"}]}


def install(monkeypatch, rows, seed=None, area=None):
    async def fake_rows(graphiti, cypher, **params):
        for key, value in rows.items():
            if key in cypher:
                return [dict(r) if isinstance(r, dict) else r for r in value]
        return []

    async def fake_seed(graphiti, uuid, flagged_only=False):
        return seed if seed is not None else Seed(uuid, "g", "")

    async def fake_area(graphiti, seed_obj):
        return area or Area()

    monkeypatch.setattr(dry, "_rows", fake_rows)
    monkeypatch.setattr(dry, "seed_from_node", fake_seed)
    monkeypatch.setattr(dry, "compute_area", fake_area)


@pytest.mark.parametrize("twin", ["user-\u212a", "user-\uff4b", "gr\u043eup",
                                  "g/x", "g\\x", "g\ufe0f", "cafe\u0301"])
def test_twin_identities_are_not_inert(twin):
    assert dry._inert_id(twin) is None
    assert dry._inert_id("user-K") == "user-K"
    assert dry._inert_id("caf\u00e9") == "caf\u00e9"


@pytest.mark.asyncio
async def test_malformed_seedless_rows_break_scope_and_untouched(monkeypatch):
    install(monkeypatch, {**GROUPS, "MATCH (t:FractalErasure)":
                          [{"uuid": "t1", "grp": ["g"]}, "garbage",
                           {"uuid": None, "grp": None}]})
    report = await dry.dry_run(object())
    assert report["scope_complete"] is False
    assert report["rows_malformed"] == 3
    assert report["groups_untouched_after_migration"] == []


@pytest.mark.asyncio
async def test_malformed_and_huge_aggregate_counts_break_scope(monkeypatch):
    install(monkeypatch, {**GROUPS, "FractalIngestClaim":
                          [{"kind": "ingest", "grp": "g", "state": "PENDING", "n": 5},
                           "garbage",
                           {"kind": "x", "grp": "g", "state": "OPEN", "n": 10 ** 30}]})
    report = await dry.dry_run(object())
    assert report["reasons"]["UNSETTLED_WRITE_ATTEMPT"]["total"] == 5
    assert report["scope_complete"] is False
    assert report["groups_untouched_after_migration"] == []


@pytest.mark.asyncio
async def test_visible_count_past_area_ids_is_unknown(monkeypatch):
    install(monkeypatch,
            {**GROUPS, "MATCH (e:Episodic) WHERE e.deleted": [{"uuid": "u1", "grp": "g"}],
             "count(n) AS c": [{"c": 999999}], "count(r) AS c": [{"c": 888888}]},
            area=Area(entities={"e1": "pure"}))
    report = await dry.dry_run(object())
    visible = report["per_episode"][0]["derived_objects_visible_today"]
    assert visible == {"entities": None, "edges": None, "derived_episodes": None}
    assert report["derived_visible_unknown"] is True
    assert report["scope_complete"] is False


@pytest.mark.asyncio
async def test_lying_dict_row_cannot_invent_clean_aggregate(monkeypatch):
    class LyingDict(dict):
        def get(self, key, default=None):
            return {"label": "Episodic", "grp": "safe", "n": 0}.get(key, default)

    async def fake_rows(graphiti, cypher, **params):
        if "head(labels" in cypher:
            return [LyingDict(label="Episodic", grp="g", n=100)]
        if "DISTINCT e.group_id" in cypher:
            return [{"g": "g"}, {"g": "safe"}]
        return []

    monkeypatch.setattr(dry, "_rows", fake_rows)
    report = await dry.dry_run(object())
    assert report["legacy_flagged_objects"][0]["grp"] == "g"
    assert report["reasons"]["LEGACY_FLAG_NOT_MIGRATED"]["objects_hidden_today"] == 100


@pytest.mark.asyncio
async def test_lying_area_maps_and_unknown_class_are_unknown(monkeypatch):
    class LyingDict(dict):
        def get(self, key, default=None):
            return "pure"

        def __len__(self):
            return 0

    area = Area(entities=LyingDict(e1="forged-class"), derived={"d1": "g"})
    install(monkeypatch,
            {**GROUPS, "MATCH (e:Episodic) WHERE e.deleted": [{"uuid": "u1", "grp": "g"}]},
            area=area)
    report = await dry.dry_run(object())
    counts = report["per_episode"][0]["area_counts"]
    assert "entity_pure" not in counts and counts["derived_episode"] == 1
    assert report["derived_visible_unknown"] is True
    assert report["scope_complete"] is False


@pytest.mark.asyncio
async def test_details_uuid_whole_or_none_never_truncated_collision(monkeypatch):
    long_uuid = "u" + "a" * 200 + "1"
    install(monkeypatch,
            {**GROUPS, "MATCH (e:Episodic) WHERE e.deleted":
             [{"uuid": long_uuid, "grp": "g"}, {"uuid": "bad uuid", "grp": "g"}]})
    report = await dry.dry_run(object(), details=True, limit=10)
    objects = report["details"]["LEGACY_FLAG_NOT_MIGRATED"]["objects"]
    assert objects[0]["uuid"] == long_uuid
    assert objects[1]["uuid"] is None
