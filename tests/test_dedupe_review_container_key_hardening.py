"""Container/key forgery and unbounded candidates in dedupe_review."""
from core.dedupe_review import (
    MAX_CANDIDATES_KEPT, entity_candidate_report, episode_candidate_report,
)


def _ep(uid, group="g", text="same"):
    return {"uuid": uid, "group_id": group, "text": text}


def test_list_subclass_cannot_invent_rows():
    class EvilList(list):
        def __iter__(self):
            return iter([_ep("x"), _ep("y")])

    result = episode_candidate_report(EvilList())
    assert result["rows_scanned"] == 0
    assert result["candidate_groups"] == []
    honest = episode_candidate_report(EvilList([_ep("a"), _ep("b")]))
    assert honest["candidate_total"] == 1


def test_eqstr_key_cannot_forge_uuid():
    class EqStr(str):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash("uuid")

    row = {EqStr("evil"): "forged", "group_id": "g", "text": "same"}
    result = episode_candidate_report([row, _ep("b")])
    assert result["candidate_groups"] == []
    assert result["excluded_total"] == 1


def test_padded_and_slash_ids_excluded_not_cleaned():
    result = episode_candidate_report(
        [_ep(" a "), _ep("../../etc"), _ep("b", group=" g "), _ep("c")])
    assert result["candidate_groups"] == []
    assert result["excluded_total"] == 3


def test_lying_len_body_and_huge_padding_id_refused():
    class Lying(str):
        def __len__(self):
            return 1

    result = episode_candidate_report(
        [_ep("a", text=Lying("x" * 2_000_000)), _ep(" " * 100_000 + "b")])
    assert result["excluded_total"] == 2
    assert result["candidate_groups"] == []


def test_candidates_and_uuids_bounded_with_totals():
    rows = [_ep(f"u{i}", text=f"body{i // 2}")
            for i in range(2 * (MAX_CANDIDATES_KEPT + 5))]
    result = episode_candidate_report(rows)
    assert len(result["candidate_groups"]) == MAX_CANDIDATES_KEPT
    assert result["candidate_total"] == MAX_CANDIDATES_KEPT + 5
    many = episode_candidate_report([_ep(f"u{i}") for i in range(1500)])
    group = many["candidate_groups"][0]
    assert len(group["uuids"]) == 1000
    assert group["uuid_total"] == 1500
    assert group["authorized_to_delete"] is False


def test_entity_candidates_bounded_and_honest_pair_kept():
    rows = [{"uuid": f"u{i}", "group_id": "g",
             "normalized_name": f"name{i // 2}"}
            for i in range(2 * (MAX_CANDIDATES_KEPT + 2))]
    result = entity_candidate_report(rows)
    assert len(result["candidate_groups"]) == MAX_CANDIDATES_KEPT
    assert result["candidate_total"] == MAX_CANDIDATES_KEPT + 2
    assert result["candidate_groups"][0]["authorized_to_merge"] is False
