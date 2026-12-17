"""Mc-virama twins and punctuation phantoms in dedupe_review.

The 9 Mc viramas/musical stems render as nothing after a base letter,
so "personal"+U+A9C0 minted an invisible twin partition and
"unknown"+U+A9C0 slipped past the unknown exclusion; punctuation/
currency-only "..."/"$" attested phantom ids, bodies and names.
"""
import pytest

from core.dedupe_review import (
    _clean_id, entity_candidate_report, episode_candidate_report)

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]


@pytest.mark.parametrize("v", VIRAMAS)
def test_virama_twin_id_refused(v):
    assert _clean_id("personal" + v) is None
    assert _clean_id("unknown" + v) is None


@pytest.mark.parametrize("phantom", ["...", "---", "$", "€", "___", "///"])
def test_punctuation_phantom_id_refused(phantom):
    assert _clean_id(phantom) is None


@pytest.mark.parametrize("honest", ["café", "Велан", "$100", "☀", "का", "42"])
def test_honest_id_kept(honest):
    assert _clean_id(honest) == honest


def test_unknown_virama_group_not_a_candidate():
    rows = [{"uuid": "a1", "group_id": "unknown\ua9c0", "text": "real body"},
            {"uuid": "a2", "group_id": "unknown\ua9c0", "text": "real body"}]
    report = episode_candidate_report(rows)
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 2


@pytest.mark.parametrize("body", ["...", "---", "$", "\ua9c0", "///"])
def test_phantom_body_not_a_duplicate_candidate(body):
    rows = [{"uuid": "a1", "group_id": "g", "text": body},
            {"uuid": "a2", "group_id": "g", "text": body}]
    report = episode_candidate_report(rows)
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 2


def test_virama_twin_name_excluded_not_silently_dropped():
    rows = [{"uuid": "a1", "group_id": "g", "normalized_name": "alice\ua9c0"},
            {"uuid": "a2", "group_id": "g", "normalized_name": "alice"}]
    report = entity_candidate_report(rows)
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 1


@pytest.mark.parametrize("name", ["...", "$", "---"])
def test_phantom_name_not_a_candidate(name):
    rows = [{"uuid": "a1", "group_id": "g", "normalized_name": name},
            {"uuid": "a2", "group_id": "g", "normalized_name": name}]
    report = entity_candidate_report(rows)
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 2


def test_honest_duplicate_still_a_candidate():
    rows = [{"uuid": "a1", "group_id": "g", "text": "☀ real"},
            {"uuid": "a2", "group_id": "g", "text": "☀ real"}]
    assert episode_candidate_report(rows)["candidate_total"] == 1
    rows = [{"uuid": "a1", "group_id": "g", "normalized_name": "का"},
            {"uuid": "a2", "group_id": "g", "normalized_name": "का"}]
    assert entity_candidate_report(rows)["candidate_total"] == 1
