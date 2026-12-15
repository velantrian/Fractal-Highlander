"""Luna V/W probes: cyclic graph bounded traversal; mid-write atomicity.

Lab-level (LadybugDB) checks, not Neo4j/core acceptance.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fractal_lab.backends.ladybug_adapter import LadybugAdapter


def _seed_cycle(adapter: LadybugAdapter) -> None:
    adapter.ensure_smoke_schema()
    adapter.unsafe_execute(
        "CREATE (a:LabPerson {name: 'A', age: 1}), "
        "(b:LabPerson {name: 'B', age: 2}), "
        "(c:LabPerson {name: 'C', age: 3}), "
        "(a)-[:LabKnows {since: 1}]->(b), "
        "(b)-[:LabKnows {since: 2}]->(c), "
        "(c)-[:LabKnows {since: 3}]->(a)"
    )


def test_cycle_bounded_traversal_terminates_without_revisiting(tmp_path: Path):
    with LadybugAdapter(tmp_path / "cycle.lbdb", disposable=True) as adapter:
        _seed_cycle(adapter)
        rows = adapter.execute(
            "MATCH (a:LabPerson {name: 'A'})-[:LabKnows*1..3]->(b:LabPerson) "
            "RETURN DISTINCT b.name ORDER BY b.name"
        )
        assert [row[0] for row in rows] == ["A", "B", "C"]


def test_failed_write_rolls_back_partial_graph(tmp_path: Path):
    with LadybugAdapter(tmp_path / "atomic.lbdb", disposable=True) as adapter:
        adapter.ensure_smoke_schema()
        adapter.unsafe_execute("BEGIN TRANSACTION")
        adapter.unsafe_execute("CREATE (p:LabPerson {name: 'Ghost', age: 9})")
        adapter.unsafe_execute("ROLLBACK")
        rows = adapter.execute(
            "MATCH (p:LabPerson {name: 'Ghost'}) RETURN p.name"
        )
        assert list(rows) == []


def test_duplicate_primary_key_write_leaves_prior_state(tmp_path: Path):
    with LadybugAdapter(tmp_path / "dup.lbdb", disposable=True) as adapter:
        _seed_cycle(adapter)
        with pytest.raises(RuntimeError):
            adapter.unsafe_execute("CREATE (p:LabPerson {name: 'A', age: 99})")
        rows = adapter.execute(
            "MATCH (p:LabPerson) RETURN p.name, p.age ORDER BY p.name"
        )
        assert [list(row) for row in rows] == [["A", 1], ["B", 2], ["C", 3]]
