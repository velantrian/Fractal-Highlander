"""AH/AI probes: raw execute() write-gate bypass matrix.

execute() is read-only: every write/DDL/transaction-control shape below
must be refused before the driver, however it is cased or commented, and
must leave both the erased node absent and its tombstone intact. The same
words as data (quoted literal, bound parameter) stay readable. Lab-level
(LadybugDB) checks, not Neo4j/core acceptance; unsafe_execute() remains
the explicit, named bypass for test seeding only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fractal_lab.backends.ladybug_adapter import LadybugAdapter, UnsafeRawWriteError

BYPASS_ATTEMPTS = [
    "CREATE (p:LabPerson {name: 'Gone', age: 7})",
    "create (p:LabPerson {name: 'Gone', age: 7})",
    "/* restore */ CREATE (p:LabPerson {name: 'Gone', age: 7})",
    "// restore\nCREATE (p:LabPerson {name: 'Gone', age: 7})",
    "MERGE (p:LabPerson {name: 'Gone', age: 7})",
    "UNWIND [{name: 'Gone', age: 7}] AS row CREATE (p:LabPerson {name: row.name, age: row.age})",
    "MATCH (p:LabPerson {name: 'Kept'}) SET p.name = 'Gone'",
    "MATCH (t:LabTombstone {name: 'Gone'}) DELETE t",
    "MATCH (p:LabPerson) DETACH DELETE p",
    "DROP TABLE LabTombstone",
    "COPY LabPerson FROM 'snapshot.csv'",
    "BEGIN TRANSACTION",
    "MATCH (p:LabPerson) RETURN p.name; CREATE (q:LabPerson {name: 'Gone', age: 7})",
    "CREATE/**/ (p:LabPerson {name: 'Gone', age: 7})",
    "IMPORT DATABASE 'snapshot'",
    "ANALYZE LabPerson",
]


@pytest.mark.parametrize("query", BYPASS_ATTEMPTS)
def test_raw_write_bypass_matrix_is_refused(tmp_path: Path, query: str):
    with LadybugAdapter(tmp_path / "gate.lbdb", disposable=True) as adapter:
        adapter.create_person("Gone", 7)
        adapter.create_person("Kept", 8)
        adapter.erase_person("Gone")
        with pytest.raises(UnsafeRawWriteError):
            adapter.execute(query)
        rows = adapter.execute("MATCH (p:LabPerson) RETURN p.name ORDER BY p.name")
        assert [row[0] for row in rows] == ["Kept"]
        assert adapter.is_tombstoned("Gone") is True


def test_write_words_as_data_stay_readable(tmp_path: Path):
    with LadybugAdapter(tmp_path / "data.lbdb", disposable=True) as adapter:
        adapter.create_person("CREATE", 1)
        adapter.create_person("Kept", 8)
        rows = adapter.execute(
            "MATCH (p:LabPerson) WHERE p.name = 'CREATE' RETURN p.name"
        )
        assert [row[0] for row in rows] == ["CREATE"]
        rows = adapter.execute(
            "MATCH (p:LabPerson) WHERE p.name = $name RETURN p.name",
            parameters={"name": "DELETE"},
        )
        assert list(rows) == []
        # A longer identifier containing a keyword is not a write clause.
        rows = adapter.execute(
            "MATCH (p:LabPerson) RETURN p.name AS created ORDER BY created"
        )
        assert [row[0] for row in rows] == ["CREATE", "Kept"]


@pytest.mark.parametrize(
    "query",
    [
        # Comment/backtick-split keywords are two tokens for the Ladybug
        # parser too: the gate lets them through, the driver refuses them.
        "CR/**/EATE (p:LabPerson {name: 'Gone', age: 7})",
        "`CREATE` (p:LabPerson {name: 'Gone', age: 7})",
    ],
)
def test_split_keyword_is_refused_by_driver(tmp_path: Path, query: str):
    with LadybugAdapter(tmp_path / "split.lbdb", disposable=True) as adapter:
        adapter.create_person("Gone", 7)
        adapter.erase_person("Gone")
        with pytest.raises(RuntimeError):
            adapter.execute(query)
        rows = adapter.execute("MATCH (p:LabPerson) RETURN p.name")
        assert list(rows) == []
        assert adapter.is_tombstoned("Gone") is True
