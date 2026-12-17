"""Erasure dry-run group skeleton twins (2026-12-16 probe).

A pure-script respelling ("ace" beside Cyrillic "асе") or a same-script
twin ("personal" beside "persona1") passes the within-id checks alone
yet partitions separately, so the report could call the real group
untouched while the flagged episode hid under its visual twin. Two
distinct group ids sharing one skeleton anywhere in the evidence make
scope incomplete and no group proven untouched; ids stay verbatim and
a lone twin-shaped group stays honest.
"""
import pytest

import core.erasure_dry_run as dry
from core.erasure_scope import Area, Seed

BASE = {"head(labels": [{"label": "Episodic", "grp": "g", "n": 1}],
        "count(n) AS c": [{"c": 0}], "count(r) AS c": [{"c": 0}],
        "count(DISTINCT r)": [{"c": 0}]}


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


@pytest.mark.parametrize("real,twin", [
    ("personal", "persona1"), ("personal", "personaI"),
    ("groupO", "group0"), ("ace", "асе"), ("ACE", "ᎪᏟᎬ"),
    ("l1", "ӏ1"), ("hou", "հօս"), ("Personal", "personal"),
])
@pytest.mark.asyncio
async def test_twin_group_blocks_untouched_claim(monkeypatch, real, twin):
    install(monkeypatch,
            {**BASE, "MATCH (e:Episodic) WHERE e.deleted":
             [{"uuid": "u1", "grp": twin}],
             "RETURN DISTINCT e.group_id": [{"g": real}, {"g": twin},
                                           {"g": "safe"}]},
            seed=Seed("u1", twin, ""), area=Area(entities={"e1": "pure"}))
    report = await dry.dry_run(object())
    assert sorted(report["groups_twin_collision"]) == sorted([real, twin])
    assert report["scope_complete"] is False
    assert report["groups_untouched_after_migration"] == []
    assert real in report["groups_scope_unknown"]
    assert twin in report["groups_scope_unknown"]
    # Evidence stays verbatim, never merged into one identity.
    assert real in report["groups_seen"] and twin in report["groups_seen"]


@pytest.mark.asyncio
async def test_twin_only_in_aggregate_rows_still_collides(monkeypatch):
    install(monkeypatch,
            {**BASE, "MATCH (e:Episodic) WHERE e.deleted":
             [{"uuid": "u1", "grp": "g"}],
             "RETURN DISTINCT e.group_id": [{"g": "g"}, {"g": "safe"}],
             "head(labels": [{"label": "Episodic", "grp": "ace", "n": 1},
                             {"label": "Episodic", "grp": "асе", "n": 1}]},
            seed=Seed("u1", "g", ""), area=Area(entities={"e1": "pure"}))
    report = await dry.dry_run(object())
    assert sorted(report["groups_twin_collision"]) == sorted(["ace", "асе"])
    assert report["scope_complete"] is False
    assert report["groups_untouched_after_migration"] == []


@pytest.mark.asyncio
async def test_lone_twin_shaped_group_stays_clean(monkeypatch):
    install(monkeypatch,
            {**BASE, "MATCH (e:Episodic) WHERE e.deleted":
             [{"uuid": "u1", "grp": "persona1"}],
             "RETURN DISTINCT e.group_id": [{"g": "persona1"}, {"g": "safe"}]},
            seed=Seed("u1", "persona1", ""), area=Area(entities={"e1": "pure"}))
    report = await dry.dry_run(object())
    assert report["groups_twin_collision"] == []
    assert report["scope_complete"] is True
    assert report["groups_untouched_after_migration"] == ["safe"]


@pytest.mark.parametrize("a,b", [("s5", "55"), ("burn", "bum"),
                                 ("clear", "dear"), ("vvave", "wave")])
def test_readably_distinct_ids_do_not_collide(a, b):
    assert dry._twin_collisions([a, b]) == set()
