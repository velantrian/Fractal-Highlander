"""AA/AB probes: diamond traversal dedupe; erased-node resurrection.

Lab-level (LadybugDB) checks, not Neo4j/core acceptance. AB was a strict
xfail while raw execute() bypassed the tombstone guard; execute() is now
read-only, so the raw CREATE restore attempt must be refused outright.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fractal_lab.backends.ladybug_adapter import LadybugAdapter, UnsafeRawWriteError


def _seed_diamond(adapter: LadybugAdapter) -> None:
    adapter.ensure_smoke_schema()
    adapter.unsafe_execute(
        "CREATE (a:LabPerson {name: 'A', age: 1}), "
        "(b:LabPerson {name: 'B', age: 2}), "
        "(c:LabPerson {name: 'C', age: 3}), "
        "(d:LabPerson {name: 'D', age: 4}), "
        "(a)-[:LabKnows {since: 1}]->(b), "
        "(a)-[:LabKnows {since: 2}]->(c), "
        "(b)-[:LabKnows {since: 3}]->(d), "
        "(c)-[:LabKnows {since: 4}]->(d)"
    )


def test_diamond_traversal_returns_shared_node_once(tmp_path: Path):
    with LadybugAdapter(tmp_path / "diamond.lbdb", disposable=True) as adapter:
        _seed_diamond(adapter)
        rows = adapter.execute(
            "MATCH (a:LabPerson {name: 'A'})-[:LabKnows*1..2]->(b:LabPerson) "
            "RETURN DISTINCT b.name ORDER BY b.name"
        )
        names = [row[0] for row in rows]
        assert names == ["B", "C", "D"]
        assert names.count("D") == 1


def test_erased_node_cannot_be_resurrected_from_snapshot(tmp_path: Path):
    with LadybugAdapter(tmp_path / "resurrect.lbdb", disposable=True) as adapter:
        adapter.create_person("Gone", 7)
        snapshot = [
            list(row)
            for row in adapter.execute(
                "MATCH (p:LabPerson {name: 'Gone'}) RETURN p.name, p.age"
            )
        ]
        assert snapshot == [["Gone", 7]]
        adapter.erase_person("Gone")
        # Restore attempt from the local snapshot via raw Cypher: refused.
        with pytest.raises(UnsafeRawWriteError):
            adapter.execute(
                "CREATE (p:LabPerson {name: $name, age: $age})",
                parameters={"name": snapshot[0][0], "age": snapshot[0][1]},
            )
        rows = adapter.execute(
            "MATCH (p:LabPerson {name: 'Gone'}) RETURN p.name"
        )
        assert list(rows) == [], "erased node must stay absent after restore"
