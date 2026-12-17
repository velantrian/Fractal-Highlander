"""queries.dedupe_entities grouped by exact (normalized_name,
group_id) and folded uuids by casefold only, while queries.dedupe
and core.dedupe_review group by the central identity skeleton:
twin scopes ("log1"/"logl", "ace"/Cyrillic "асе") hid real entity
duplicates, twin uuids ("ep1"/"epl") manufactured a duplicate pair
out of one entity, and a self-merge under a twin spelling was
allowed (2026-12-16 probe, HOLES=10). Grouping/identity now use
the central skeleton; case still separates namespaces (mirror of
queries.dedupe), exact spellings stay verbatim in rows, and a
mutation group spanning twin scope spellings refuses.
"""
import asyncio

import pytest

from queries.dedupe_entities import (
    deduplicate_entities,
    group_entities,
    mark_entity_deleted,
    merge_entity_relationships,
)


def _e(uuid, name="ace", group="personal"):
    return {"uuid": uuid, "name": name,
            "normalized_name": name, "group_id": group}


@pytest.mark.parametrize("g1,g2", [
    ("log1", "logl"),
    ("dataO", "data0"),
    ("ace", "асе"),          # Latin vs Cyrillic look-alikes
    ("teamI", "team1"),
    ("ao", "αο"),            # Latin vs Greek look-alikes
])
def test_twin_group_scope_does_not_hide_duplicate(g1, g2):
    groups = group_entities([_e("u1", group=g1), _e("u2", group=g2)])
    assert len(groups) == 1
    (group,) = groups.values()
    assert [item["group_id"] for item in group] == [g1, g2]  # verbatim


@pytest.mark.parametrize("u1,u2", [
    ("ep1", "epl"), ("epO", "ep0"), ("ace1", "асе1"), ("EP1", "ep1"),
])
def test_twin_uuid_is_one_entity_not_a_duplicate_pair(u1, u2):
    groups = group_entities([_e(u1), _e(u2)])
    assert sum(len(g) for g in groups.values()) == 1


def test_twin_uuid_under_two_identities_still_conflicts():
    with pytest.raises(ValueError, match="two identities"):
        group_entities([_e("ep1"), _e("epl", name="other")])


def test_twin_normalized_name_groups_together():
    groups = group_entities([_e("u1", name="ace"), _e("u2", name="асе")])
    assert len(groups) == 1
    assert len(next(iter(groups.values()))) == 2


def test_case_still_separates_namespaces():
    groups = group_entities([_e("u1", group="Personal"),
                             _e("u2", group="personal")])
    assert len(groups) == 2


def test_s5_and_55_stay_distinct():
    # Central skeleton judgement: S/5 is not folded.
    groups = group_entities([_e("s5"), _e("55")])
    assert sum(len(g) for g in groups.values()) == 2


def test_honest_duplicate_still_found():
    groups = group_entities([_e("u1"), _e("u2")])
    assert [len(g) for g in groups.values()] == [2]


class _Driver:
    async def execute_query(self, query, **params):
        class _Result:
            records = [{"updated": 1, "moved": 0, "deleted": 0,
                        "from_count": 1, "to_count": 1}]
        return _Result()


@pytest.mark.parametrize("fn", [mark_entity_deleted,
                                merge_entity_relationships])
def test_self_merge_under_twin_spelling_refused(fn):
    with pytest.raises(ValueError, match="itself"):
        asyncio.run(fn(_Driver(), "ep1", "epl", group_id="personal"))


def test_mutation_across_twin_scope_spellings_refused():
    entities = [_e("u1", group="log1"), _e("u2", group="logl")]
    with pytest.raises(ValueError, match="twin group_id spellings"):
        asyncio.run(deduplicate_entities(
            _Driver(), entities, allow_mutation=True))
