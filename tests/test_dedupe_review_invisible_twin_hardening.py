"""Invisible twins must not mint parallel partitions in dedupe review.

Co/Cn/blank glyphs and NFD spellings rendered identical to a real
group/uuid: "unknown\\ue000" slipped past the unknown exclusion and
formed a candidate, "uuid\\ue000" manufactured a self-duplicate of one
episode, and an invisible-only body attested a duplicate candidate.
"""
import pytest

from core.dedupe_review import entity_candidate_report, episode_candidate_report

U1 = "11111111-1111-4111-8111-111111111111"
U2 = "22222222-2222-4222-8222-222222222222"


def _ep(uid, group, text="hello world"):
    return {"uuid": uid, "group_id": group, "text": text}


@pytest.mark.parametrize("twin", [
    "personal\ue000", "personal\ufffe", "personal\u2800",
    "personal\u115f", "cafe\u0301",
])
def test_invisible_or_nfd_group_twin_excluded(twin):
    report = episode_candidate_report([_ep(U1, "personal"), _ep(U2, twin)])
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 1


@pytest.mark.parametrize("group", ["unknown\ue000", "unknown\u2800"])
def test_unknown_twin_does_not_form_candidate(group):
    report = episode_candidate_report([_ep(U1, group), _ep(U2, group)])
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 2


def test_uuid_invisible_twin_is_not_self_duplicate():
    report = episode_candidate_report(
        [_ep(U1, "personal"), _ep(U1 + "\ue000", "personal")])
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 1


def test_invisible_only_body_excluded():
    report = episode_candidate_report(
        [_ep(U1, "personal", "\ue000"), _ep(U2, "personal", "\ue000")])
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 2


def test_entity_name_invisible_twin_excluded():
    report = entity_candidate_report([
        {"uuid": U1, "group_id": "personal", "normalized_name": "alice\ue000"},
        {"uuid": U2, "group_id": "personal", "normalized_name": "alice"},
    ])
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 1


def test_clean_pair_still_candidate():
    report = episode_candidate_report([_ep(U1, "personal"), _ep(U2, "personal")])
    assert report["candidate_total"] == 1
    assert report["excluded_total"] == 0
