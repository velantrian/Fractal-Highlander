"""Bounds/log-safety for datetime_utils + dedupe_review (2026-12-15 cycle).

Probed defects: invalid datetime strings and unknown objects were logged
raw and unbounded (log forging via embedded newlines); Neo4j Date
(to_native -> date) was dropped; a to_native minting fresh wrappers
recursed forever; dedupe scan hung on endless iterables, kept unbounded
excluded/id/name in the report, and a UUID in another case manufactured
a self-duplicate candidate.
"""
import itertools
import logging
from datetime import date, datetime, timezone

import pytest

from core.datetime_utils import calculate_recency_days, dt_to_iso, normalize_dt
from core.dedupe_review import (
    MAX_EXCLUDED_KEPT,
    MAX_ROWS,
    entity_candidate_report,
    episode_candidate_report,
)

UUID_A = "123e4567-e89b-12d3-a456-426614174000"


def test_invalid_string_not_logged_raw(caplog):
    with caplog.at_level(logging.WARNING, logger="core.datetime_utils"):
        assert normalize_dt("x\nFAKE LOG LINE " + "A" * 5000) is None
    assert "FAKE LOG LINE" not in caplog.text
    assert "A" * 100 not in caplog.text


def test_unknown_object_repr_not_logged(caplog):
    class Evil:
        def __repr__(self):
            return "E\nFAKE2 " + "B" * 5000

    with caplog.at_level(logging.WARNING, logger="core.datetime_utils"):
        assert normalize_dt(Evil()) is None
        assert dt_to_iso(Evil()) is None
        # Contract change 2026-12-16: unparseable age is math.inf,
        # not 0.0 "fresh".
        import math
        assert calculate_recency_days(Evil()) == math.inf
    assert "FAKE2" not in caplog.text
    assert "B" * 100 not in caplog.text


def test_overlong_datetime_string_refused_but_honest_iso_ok():
    assert normalize_dt("2024-01-02T03:04:05Z" + " " * 500) is None
    assert normalize_dt("2024-01-02T03:04:05.123456+00:00") == datetime(
        2024, 1, 2, 3, 4, 5, 123456, tzinfo=timezone.utc)


def test_neo4j_date_native_is_midnight_utc():
    class NeoDate:
        def to_native(self):
            return date(2024, 1, 2)

    assert normalize_dt(NeoDate()) == datetime(2024, 1, 2, tzinfo=timezone.utc)


def test_to_native_self_and_fresh_wrappers_terminate():
    class SelfRef:
        def to_native(self):
            return self

    class Fresh:
        def to_native(self):
            return Fresh()

    class Unsupported:
        def to_native(self):
            return object()

    assert normalize_dt(SelfRef()) is None
    assert normalize_dt(Fresh()) is None
    assert normalize_dt(Unsupported()) is None


def test_evil_tzinfo_and_attribute_do_not_raise():
    from datetime import timedelta, tzinfo

    class EvilTz(tzinfo):
        def utcoffset(self, dt):
            raise RuntimeError("boom\nFAKE")

        def dst(self, dt):
            return timedelta(0)

    class EvilAttr:
        @property
        def to_native(self):
            raise RuntimeError("boom")

    assert normalize_dt(datetime(2024, 1, 2, tzinfo=EvilTz())) is None
    assert normalize_dt(EvilAttr()) is None


def test_uuid_case_variant_is_not_self_duplicate():
    report = episode_candidate_report([
        {"uuid": UUID_A.upper(), "group_id": "g", "text": "hello world"},
        {"uuid": UUID_A, "group_id": "g", "text": "hello world"},
    ])
    assert report["candidate_groups"] == []
    entities = entity_candidate_report([
        {"uuid": "{" + UUID_A.upper() + "}", "group_id": "g",
         "normalized_name": "anna"},
        {"uuid": UUID_A, "group_id": "g", "normalized_name": "anna"},
    ])
    assert entities["candidate_groups"] == []


def test_endless_iterable_scan_is_bounded_and_reported():
    rows = itertools.repeat({"uuid": "a", "group_id": "g", "text": "x"})
    report = episode_candidate_report(rows)
    assert report["rows_scanned"] == MAX_ROWS
    assert report["truncated"] is True
    assert report["candidate_groups"] == []


def test_excluded_list_bounded_with_honest_total():
    report = episode_candidate_report([{}] * 50_000)
    assert len(report["excluded"]) == MAX_EXCLUDED_KEPT
    assert report["excluded_total"] == 50_000
    assert report["truncated"] is False


def test_huge_id_name_body_excluded_not_echoed():
    report = episode_candidate_report([
        {"uuid": "u" * 100_000, "group_id": "g", "text": "x"},
        {"uuid": "v", "group_id": "g", "text": "x"},
        {"uuid": "w", "group_id": "g", "text": "y" * 1_000_001},
    ])
    assert report["candidate_groups"] == []
    assert report["excluded_total"] == 2
    entities = entity_candidate_report([
        {"uuid": "a", "group_id": "g", "normalized_name": "n" * 200_000},
        {"uuid": "b", "group_id": "g", "normalized_name": "n" * 200_000},
    ])
    assert entities["candidate_groups"] == []
    assert entities["excluded_total"] == 2


def test_non_iterable_rows_raise_typeerror():
    with pytest.raises(TypeError):
        episode_candidate_report(42)
    with pytest.raises(TypeError):
        entity_candidate_report(None)
