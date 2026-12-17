"""Entity normalized_name mixed-script twins must not vanish silently.

Probed 2026-12-16: a Cyrillic-а twin of "alice" formed its own clean
candidate group beside "alice", and a lone twin was neither a
candidate nor excluded — the report attested a complete scan while a
look-alike entity sat invisible. Ids/groups already refuse mixed
confusable scripts; the stored name did not. Multi-word names whose
each word is one script ("Москва City", "Анна-Maria") stay legal.
"""
import uuid

import pytest

from core.dedupe_review import entity_candidate_report


def _row(n, name, group="personal"):
    return {"uuid": str(uuid.UUID(int=n)), "group_id": group,
            "normalized_name": name}


TWINS = [
    "аlice",          # Cyrillic а
    "alicе",          # Cyrillic е
    "Αlice",          # Greek Alpha
    "Kelvin",         # Kelvin sign -> K under NFKC
    "Ångstrom",       # Angstrom sign -> Å under NFKC
    "john аlice",     # twin in second word
    "аlice smith",    # twin in first word
    "anna-аlice",     # twin after hyphen
]


@pytest.mark.parametrize("twin", TWINS)
def test_mixed_script_name_twin_excluded_not_silent(twin):
    report = entity_candidate_report([_row(1, "alice"), _row(2, "alice"),
                                      _row(3, twin)])
    names = [c["normalized_name"] for c in report["candidate_groups"]]
    assert names == ["alice"]
    assert report["excluded_total"] == 1
    assert report["excluded"][0]["uuid"] == str(uuid.UUID(int=3))


@pytest.mark.parametrize("twin", TWINS)
def test_twin_pair_does_not_mint_clean_candidate(twin):
    report = entity_candidate_report([_row(1, twin), _row(2, twin)])
    assert report["candidate_groups"] == []
    assert report["excluded_total"] == 2


@pytest.mark.parametrize("name", [
    "alice", "алиса", "Москва City", "Анна-Maria", "café", "naïve",
    "北京Beijing", "o'brien", "jean-luc", "москва city", "Ångström",
    "Kelvin", "a", "я", "agent 47", "☀ sun",
])
def test_honest_names_stay_legal(name):
    report = entity_candidate_report([_row(1, name), _row(2, name)])
    assert report["excluded_total"] == 0
    assert report["candidate_total"] == 1
    assert report["candidate_groups"][0]["uuid_total"] == 2
