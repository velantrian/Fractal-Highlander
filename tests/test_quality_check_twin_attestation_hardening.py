"""quality_check twin/attestation hardening: Unknown merge, phantom zero,
label-order split, missing records, breakdown flood, hung driver."""
import asyncio

import pytest

import queries.quality_check as qc
from queries.quality_check import MAX_BREAKDOWN_TYPES, summarize_graph_quality as summarize


def test_real_unknown_label_does_not_merge_with_unlabeled():
    summary = summarize(
        [{"labels": [], "cnt": 5},
         {"labels": ["Unknown"], "cnt": 7},
         {"labels": ["unknown"], "cnt": 11},
         {"labels": ["Person"], "cnt": 1}], [])
    assert summary["node_breakdown"] == {"Person": 1, "Unknown": 5}
    assert summary["total_nodes"] == 6
    assert summary["malformed_records"] == 2


def test_zero_count_node_row_attests_no_phantom_type():
    summary = summarize(
        [{"labels": ["Ghost"], "cnt": 0},
         {"labels": ["Person"], "cnt": 2}],
        [{"cnt": 0}])  # grouped count() never yields 0: edge row is malformed too
    assert summary["node_breakdown"] == {"Person": 2}
    assert summary["total_edges"] == 0
    assert summary["malformed_records"] == 2


def test_label_set_key_is_order_and_duplicate_canonical():
    summary = summarize(
        [{"labels": ["B", "A"], "cnt": 1},
         {"labels": ["A", "B"], "cnt": 2},
         {"labels": ["A", "A"], "cnt": 4},
         {"labels": ["A+B"], "cnt": 8}], [])  # separator forgery refused
    assert summary["node_breakdown"] == {"A": 4, "A+B": 3}
    assert summary["total_nodes"] == 7
    assert summary["malformed_records"] == 1


def test_missing_records_is_malformed_not_empty_graph():
    summary = summarize(None, None)
    assert summary["total_nodes"] == 0
    assert summary["malformed_records"] == 2
    assert summarize([], [])["malformed_records"] == 0


def test_breakdown_distinct_types_capped():
    rows = [{"labels": [f"T{i}"], "cnt": 1}
            for i in range(MAX_BREAKDOWN_TYPES + 5)]
    summary = summarize(rows, [])
    assert len(summary["node_breakdown"]) == MAX_BREAKDOWN_TYPES
    assert summary["total_nodes"] == MAX_BREAKDOWN_TYPES
    assert summary["malformed_records"] == 5


def test_hung_driver_times_out_fail_closed(monkeypatch):
    class _Driver:
        async def execute_query(self, query):
            await asyncio.sleep(60)

    class _Graphiti:
        driver = _Driver()

    class _Client:
        async def ensure_ready(self):
            return _Graphiti()

    monkeypatch.setattr(qc, "get_graphiti_client", lambda: _Client())
    monkeypatch.setattr(qc, "QUERY_TIMEOUT_SECONDS", 0.05)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(qc.check_graph_quality(return_data=True))


def test_raising_records_property_is_malformed_not_crash(monkeypatch):
    class _Result:
        @property
        def records(self):
            raise RuntimeError("boom\nFAKE REPORT")

    class _Driver:
        async def execute_query(self, query):
            return _Result()

    class _Graphiti:
        driver = _Driver()

    class _Client:
        async def ensure_ready(self):
            return _Graphiti()

    monkeypatch.setattr(qc, "get_graphiti_client", lambda: _Client())
    summary = asyncio.run(qc.check_graph_quality(return_data=True))
    assert summary["total_nodes"] == 0
    assert summary["malformed_records"] == 2
