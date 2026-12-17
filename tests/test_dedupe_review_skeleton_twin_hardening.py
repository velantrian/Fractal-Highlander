"""Visual-twin ids/groups/names in dedupe_review (2026-12-16).

Uuids "ep1"+"epI" / "epo"+"ep0" evaded the one-uuid-one-claim
identity conflict and attested two visually identical episodes,
even manufacturing a duplicate candidate from a single body; twin
groups "o1"/"01" and twin entity names (Latin/Cyrillic "ace") split
one scope/name into two and hid the duplicate from the report.
Twin uuids now conflict (neither speaks); twin groups/names group
into one REVIEW_ONLY candidate under the first exact label.
"""
import pytest

from core.dedupe_review import (entity_candidate_report,
                                episode_candidate_report)


def _ep(uid, group="personal", text="Same body here"):
    return {"uuid": uid, "group_id": group, "text": text}


def _en(uid, name, group="personal"):
    return {"uuid": uid, "group_id": group, "normalized_name": name}


@pytest.mark.parametrize("pair", [
    ("ep1", "epI"), ("epl", "ep1"), ("epo", "ep0"), ("epO", "ep0"),
    ("ace", "асе"), ("EPa", "epa"),
])
def test_twin_uuids_conflict_and_neither_speaks(pair):
    rows = [_ep(pair[0], text="Alpha body one"),
            _ep(pair[1], text="Beta body two"),
            _ep("zz2", text="Alpha body one"),
            _ep("zz3", text="Beta body two")]
    result = episode_candidate_report(rows)
    assert set(result["identity_conflicts"]) == set(pair)
    assert result["identity_conflict_total"] == 2
    assert result["candidate_groups"] == []


def test_twin_uuids_same_body_manufacture_no_candidate():
    result = episode_candidate_report([_ep("epo"), _ep("ep0")])
    assert result["candidate_groups"] == []
    assert result["identity_conflict_total"] == 2


def test_third_twin_variant_also_silenced():
    rows = [_ep("ep1"), _ep("epI"), _ep("epl"), _ep("zz2")]
    result = episode_candidate_report(rows)
    assert set(result["identity_conflicts"]) == {"ep1", "epI", "epl"}
    assert result["identity_conflict_total"] == 3
    assert result["candidate_groups"] == []


def test_exact_repeat_still_speaks_and_real_duplicate_still_found():
    rows = [_ep("ep1"), _ep("ep1"), _ep("ep2")]
    result = episode_candidate_report(rows)
    assert result["identity_conflict_total"] == 0
    assert [c["uuids"] for c in result["candidate_groups"]] == [["ep1", "ep2"]]


def test_distinct_lookalike_free_ids_unaffected():
    # S/5, Z/2, B/8 stay distinct (readably different), as in Observer.
    rows = [_ep("eps"), _ep("ep5"), _ep("epz"), _ep("ep2")]
    result = episode_candidate_report(rows)
    assert result["identity_conflict_total"] == 0
    assert result["candidate_total"] == 1
    assert result["candidate_groups"][0]["uuid_total"] == 4


def test_twin_groups_are_one_review_scope():
    rows = [_ep("aa1", group="o1"), _ep("aa2", group="01")]
    result = episode_candidate_report(rows)
    assert result["candidate_total"] == 1
    candidate = result["candidate_groups"][0]
    assert candidate["group_id"] == "o1"  # first exact label displayed
    assert candidate["uuids"] == ["aa1", "aa2"]
    assert candidate["status"] == "REVIEW_ONLY"
    assert candidate["authorized_to_delete"] is False


def test_entity_twin_uuids_conflict():
    rows = [_en("en1", "alice"), _en("enI", "bob"), _en("en2", "alice")]
    result = entity_candidate_report(rows)
    assert set(result["identity_conflicts"]) == {"en1", "enI"}
    assert result["candidate_groups"] == []


def test_entity_twin_names_are_one_review_candidate():
    rows = [_en("en1", "ace"), _en("en2", "асе")]
    result = entity_candidate_report(rows)
    assert result["candidate_total"] == 1
    candidate = result["candidate_groups"][0]
    assert candidate["normalized_name"] == "ace"
    assert candidate["uuids"] == ["en1", "en2"]
    assert candidate["authorized_to_merge"] is False


def test_entity_twin_groups_are_one_review_scope():
    rows = [_en("en1", "alice", group="o1"),
            _en("en2", "alice", group="01")]
    result = entity_candidate_report(rows)
    assert result["candidate_total"] == 1
    assert result["candidate_groups"][0]["group_id"] == "o1"
