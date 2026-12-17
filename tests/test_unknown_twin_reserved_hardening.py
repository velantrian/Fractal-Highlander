"""Reserved "unknown" visual twins (2026-12-16).

core/dedupe_review compared group.casefold() == "unknown",
queries/quality_check label.casefold() == "unknown" and
queries/context_builder text.lower() == "unknown", so the
same-script twin "unkn0wn" (o -> 0) attested as a real
group/label/fact instead of the reserved unknown bucket, and in
free context text the Cyrillic/Greek-o twins did too.
queries/dedupe already closed its mirror via _UNKNOWN_KEY.
The reserved check now compares visual-twin identity keys;
honest "known"/"unknowable"/"personal" stay legal.
"""
import pytest

from core.dedupe_review import (entity_candidate_report,
                                episode_candidate_report)
from queries.context_builder import _one_line
from queries.quality_check import _clean_label


@pytest.mark.parametrize("group", ["unkn0wn", "UNKN0WN", "Unknown",
                                   "unknown"])
def test_episode_unknown_twin_group_excluded(group):
    result = episode_candidate_report([
        {"uuid": "ep-a", "group_id": group, "text": "same body here"},
        {"uuid": "ep-b", "group_id": group, "text": "same body here"},
    ])
    assert result["candidate_groups"] == []
    assert result["excluded_total"] == 2


@pytest.mark.parametrize("group", ["unkn0wn", "UNKN0WN"])
def test_entity_unknown_twin_group_excluded(group):
    result = entity_candidate_report([
        {"uuid": "e-a", "group_id": group, "normalized_name": "alice"},
        {"uuid": "e-b", "group_id": group, "normalized_name": "alice"},
    ])
    assert result["candidate_groups"] == []
    assert result["excluded_total"] == 2


@pytest.mark.parametrize("label", ["unkn0wn", "UNKN0WN", "Unknown"])
def test_quality_unknown_twin_label_refused(label):
    assert _clean_label(label) is None


@pytest.mark.parametrize("text", ["unkn0wn", "UNKN0WN", "unknоwn",
                                  "unknοwn", "Unknown"])
def test_context_unknown_twin_text_dropped(text):
    assert _one_line(text, 200) is None


def test_honest_neighbours_stay():
    result = episode_candidate_report([
        {"uuid": "ep-a", "group_id": "personal", "text": "same body"},
        {"uuid": "ep-b", "group_id": "personal", "text": "same body"},
    ])
    assert result["candidate_total"] == 1
    assert _clean_label("known") == "known"
    assert _clean_label("unknowable") == "unknowable"
    assert _clean_label("Person") == "Person"
    assert _one_line("known", 200) == "known"
    assert _one_line("unknowable fact", 200) == "unknowable fact"
