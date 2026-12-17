"""dedupe_review identity fields refuse box/colon separator twins.

Probed 2026-12-16: _clean_id accepted 166/170
MODEL_SEPARATOR_BOX_LOOKALIKES and the colon twins U+2236/U+02F8 in
uuid/group_id, while memory_ops/types/context_guard refuse both for
the same ids — a duplicate candidate could be attested under a twin
group ("personal│x" rendering as "personal|x") that no downstream
surface will ever touch. ASCII "|" and ":" stay legal.
"""
import pytest

from core.dedupe_review import (
    _clean_id,
    entity_candidate_report,
    episode_candidate_report,
)
from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
)

TWINS = sorted(MODEL_SEPARATOR_BOX_LOOKALIKES | IDENTIFIER_COLON_LOOKALIKES)


@pytest.mark.parametrize("ch", TWINS)
def test_group_box_colon_twin_refused(ch):
    assert _clean_id("personal" + ch + "x") is None


@pytest.mark.parametrize("ch", TWINS)
def test_uuid_box_colon_twin_refused(ch):
    assert _clean_id("ep" + ch + "1") is None


@pytest.mark.parametrize("honest", [
    "owner@home", "велан", "org.model-v2", "a|b", "café",
    "(owner)", "«owner»", "$100", "chat:0123abcd", "personal",
])
def test_honest_ids_stay_legal(honest):
    assert _clean_id(honest) == honest


def test_no_candidate_attested_under_twin_group():
    rows = [
        {"uuid": "a1", "group_id": "personal│x", "text": "hello world"},
        {"uuid": "a2", "group_id": "personal│x", "text": "hello world"},
    ]
    report = episode_candidate_report(rows)
    assert report["candidate_groups"] == []
    assert report["excluded_total"] == 2


def test_no_entity_candidate_under_colon_twin_group():
    rows = [
        {"uuid": "e1", "group_id": "chat∶0123", "normalized_name": "alice"},
        {"uuid": "e2", "group_id": "chat∶0123", "normalized_name": "alice"},
    ]
    report = entity_candidate_report(rows)
    assert report["candidate_groups"] == []
    assert report["excluded_total"] == 2


def test_honest_candidate_still_attested():
    rows = [
        {"uuid": "a1", "group_id": "chat:0123abcd", "text": "hello world"},
        {"uuid": "a2", "group_id": "chat:0123abcd", "text": "hello world"},
    ]
    report = episode_candidate_report(rows)
    assert report["candidate_total"] == 1
    assert report["candidate_groups"][0]["authorized_to_delete"] is False
