"""Identity-conflict and look-alike hardening for core/dedupe_review."""
from core.dedupe_review import entity_candidate_report, episode_candidate_report

BODY = "hello world"


def _ep(uid, group="personal", text=BODY):
    return {"uuid": uid, "group_id": group, "text": text}


def test_homoglyph_unknown_group_does_not_bypass_exclusion():
    rows = [_ep("a", "unkn\u043ewn"), _ep("b", "unkn\u043ewn")]
    result = episode_candidate_report(rows)
    assert result["candidate_groups"] == []
    assert result["excluded_total"] == 2


def test_mixed_script_group_is_excluded_not_a_parallel_partition():
    rows = [_ep("a", "pers\u043enal"), _ep("b", "personal")]
    result = episode_candidate_report(rows)
    assert result["candidate_groups"] == []
    assert result["excluded_total"] == 1


def test_internal_whitespace_and_separator_identities_excluded():
    rows = [_ep("a", "per\u2028sonal"), _ep("b", "per sonal"), _ep("c")]
    result = episode_candidate_report(rows)
    assert result["candidate_groups"] == []
    assert result["excluded_total"] == 2


def test_same_uuid_two_groups_neither_copy_speaks():
    rows = [_ep("a", "g1"), _ep("a", "g2"), _ep("b", "g2")]
    result = episode_candidate_report(rows)
    assert result["candidate_groups"] == []
    assert result["identity_conflicts"] == ["a"]
    assert result["identity_conflict_total"] == 1


def test_same_uuid_two_bodies_pairs_in_neither_group():
    rows = [_ep("a", text="body one"), _ep("a", text="body two"),
            _ep("b", text="body one"), _ep("c", text="body two")]
    result = episode_candidate_report(rows)
    assert result["candidate_groups"] == []
    assert result["identity_conflict_total"] == 1


def test_identical_repeat_listing_still_speaks():
    rows = [_ep("a"), _ep("a"), _ep("b")]
    result = episode_candidate_report(rows)
    assert result["candidate_groups"][0]["uuids"] == ["a", "b"]
    assert result["identity_conflict_total"] == 0


def test_huge_whitespace_shell_is_not_a_tiny_episode():
    rows = [_ep("a", text=" " * 5_000_000 + "x"), _ep("b", text="x")]
    result = episode_candidate_report(rows)
    assert result["candidate_groups"] == []
    assert result["excluded_total"] == 1


def test_hostile_dict_subclass_cannot_raise_or_forge():
    class Bad(dict):
        def get(self, key, default=None):
            raise RuntimeError("boom-secret")

    result = episode_candidate_report([Bad(), _ep("a"), _ep("b")])
    assert result["candidate_groups"][0]["uuids"] == ["a", "b"]
    assert "boom-secret" not in repr(result)


def test_lying_str_subclass_cannot_forge_group():
    class Lying(str):
        def strip(self, *args):
            return "personal"

    rows = [_ep("a", Lying("evil")), _ep("b")]
    result = episode_candidate_report(rows)
    assert result["candidate_groups"] == []


def test_dying_stream_keeps_partial_rows_and_says_so():
    def gen():
        yield _ep("a")
        yield _ep("b")
        raise RuntimeError("stream died")

    result = episode_candidate_report(gen())
    assert result["candidate_groups"][0]["uuids"] == ["a", "b"]
    assert result["truncated"] is True
    assert result["stream_error"] is True
    assert result["rows_scanned"] == 2


def test_entity_same_uuid_two_names_neither_speaks():
    rows = [
        {"uuid": "a", "group_id": "g", "normalized_name": "bob"},
        {"uuid": "a", "group_id": "g", "normalized_name": "alice"},
        {"uuid": "b", "group_id": "g", "normalized_name": "bob"},
        {"uuid": "c", "group_id": "g", "normalized_name": "alice"},
    ]
    result = entity_candidate_report(rows)
    assert result["candidate_groups"] == []
    assert result["identity_conflicts"] == ["a"]


def test_entity_conflict_leaves_honest_pair_intact():
    rows = [
        {"uuid": "a", "group_id": "g", "normalized_name": "bob"},
        {"uuid": "a", "group_id": "g", "normalized_name": "alice"},
        {"uuid": "b", "group_id": "g", "normalized_name": "bob"},
        {"uuid": "c", "group_id": "g", "normalized_name": "bob"},
    ]
    result = entity_candidate_report(rows)
    assert result["candidate_groups"][0]["uuids"] == ["b", "c"]
