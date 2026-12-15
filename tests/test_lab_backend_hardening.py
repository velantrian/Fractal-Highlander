"""Lab backends: identity variants must not resurrect, inputs are not coerced.

Probes (2026-12-15): erasing "Ada" left " Ada "/"ada"/"ADA" recreatable and
smoke_write_read recreated Ada outright; int names, float ages (36.9 -> 37)
and string ages were silently coerced by the driver; every is_tombstoned
re-ran 3 DDL statements; a 5 MB sqlite note was stored verbatim and
list_runs loaded the whole ledger.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fractal_lab.backends.ladybug_adapter import (
    LadybugAdapter,
    TombstonedNodeError,
    UnsafeRawWriteError,
)
from fractal_lab.backends.sqlite_meta import SqliteLabMeta


def test_erased_identity_blocks_spelling_variants(tmp_path: Path):
    with LadybugAdapter(tmp_path / "a.lbdb", disposable=True) as adapter:
        adapter.create_person("Ada", 36)
        adapter.erase_person("Ada")
        for variant in ("Ada", "ada", "ADA", " Ada ", "aDa"):
            assert adapter.is_tombstoned(variant) is True
            with pytest.raises(TombstonedNodeError):
                adapter.create_person(variant, 36)


def test_erase_removes_variant_rows_and_duplicate_variants_refused(tmp_path: Path):
    with LadybugAdapter(tmp_path / "b.lbdb", disposable=True) as adapter:
        adapter.create_person("Ada", 36)
        with pytest.raises(ValueError, match="already exists"):
            adapter.create_person("ada", 37)
        adapter.erase_person(" ADA ")
        rows = adapter.execute("MATCH (p:LabPerson) RETURN p.name")
        assert [list(row) for row in rows] == []
        adapter.erase_person("Ada")  # idempotent


def test_smoke_does_not_resurrect_tombstoned_name(tmp_path: Path):
    with LadybugAdapter(tmp_path / "c.lbdb", disposable=True) as adapter:
        assert adapter.smoke_write_read() == [["Ada", "Bob", 2020]]
        adapter.erase_person("Ada")
        with pytest.raises(TombstonedNodeError):
            adapter.smoke_write_read()


def test_person_inputs_are_validated_not_coerced(tmp_path: Path):
    with LadybugAdapter(tmp_path / "d.lbdb", disposable=True) as adapter:
        for bad_name in ("", "   ", None, 123, "Evil\nName", "x" * 201):
            with pytest.raises(ValueError):
                adapter.create_person(bad_name, 1)  # type: ignore[arg-type]
        for bad_age in (True, 36.9, "36", -5, 10**30, None):
            with pytest.raises(ValueError):
                adapter.create_person("Ok", bad_age)  # type: ignore[arg-type]
        adapter.create_person("  Trimmed  ", 5)
        rows = adapter.execute("MATCH (p:LabPerson) RETURN p.name, p.age")
        assert [list(row) for row in rows] == [["Trimmed", 5]]


def test_tombstone_check_is_one_query_after_schema(tmp_path: Path):
    with LadybugAdapter(tmp_path / "e.lbdb", disposable=True) as adapter:
        adapter.create_person("Ada", 36)
        orig = adapter._execute_raw
        calls: list[str] = []

        def counting(query, parameters=None):
            calls.append(query)
            return orig(query, parameters=parameters)

        adapter._execute_raw = counting  # type: ignore[method-assign]
        try:
            assert adapter.is_tombstoned("Ada") is False
        finally:
            adapter._execute_raw = orig  # type: ignore[method-assign]
        assert len(calls) == 1  # was 4: 3 DDL + 1 lookup, every call


def test_schema_reensured_after_table_dropped_behind_adapter(tmp_path: Path):
    with LadybugAdapter(tmp_path / "f.lbdb", disposable=True) as adapter:
        adapter.create_person("Ada", 36)
        adapter.unsafe_execute("DROP TABLE LabTombstone")
        assert adapter.is_tombstoned("Ada") is False  # re-ensured, not crashed
        adapter.erase_person("Ada")
        assert adapter.is_tombstoned("ada") is True


def test_raw_gate_refuses_adjacent_literals_and_bad_query_types(tmp_path: Path):
    with LadybugAdapter(tmp_path / "g.lbdb", disposable=True) as adapter:
        adapter.create_person("Ada", 36)
        with pytest.raises(UnsafeRawWriteError):
            adapter.execute(
                "MATCH (p:LabPerson) WHERE p.name='x'' "
                "CREATE (q:LabPerson {name:'Zed', age:1}) RETURN p.name"
            )
        # A quoted value plus a comment is still an ordinary read.
        rows = adapter.execute("RETURN 'CREATE' AS word /* note */")
        assert [list(row) for row in rows] == [["CREATE"]]
        for bad_query in (None, "", "   ", 42):
            with pytest.raises(ValueError):
                adapter.execute(bad_query)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            adapter.execute("MATCH (p:LabPerson) RETURN p.name",
                            parameters=[("x", 1)])  # type: ignore[arg-type]


def test_connect_guards(tmp_path: Path):
    with pytest.raises(ValueError):
        LadybugAdapter(tmp_path / "h.lbdb", disposable="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LadybugAdapter("")
    adapter = LadybugAdapter(tmp_path / "h.lbdb", disposable=True)
    adapter.connect()
    try:
        with pytest.raises(RuntimeError, match="already connected"):
            adapter.connect()
    finally:
        adapter.close()
    with pytest.raises(ValueError, match="directory"):
        LadybugAdapter(tmp_path).connect()


def test_disposable_reconnect_refuses_swapped_file(tmp_path: Path):
    path = tmp_path / "own.lbdb"
    adapter = LadybugAdapter(path, disposable=True)
    adapter.connect()
    adapter.create_person("Mine", 1)
    adapter.close()
    # Replace the file with a different database at the same path.
    other = tmp_path / "other.lbdb"
    with LadybugAdapter(other, disposable=True) as foreign:
        foreign.create_person("Foreign", 2)
    path.unlink()
    other.rename(path)
    with pytest.raises(FileExistsError, match="replaced"):
        adapter.connect()


def test_sqlite_meta_validation_and_bounded_list(tmp_path: Path):
    with SqliteLabMeta(tmp_path / "meta.sqlite") as meta:
        run_id = meta.record_run("ladybug", "pass", note="smoke")  # auto-schema
        assert run_id >= 1
        for bad in ((None, "ok"), ("", "ok"), ("b", ""), (123, "ok"),
                    ("b", "ok", "x" * 10_001), ("b", "ok", None)):
            with pytest.raises(ValueError):
                meta.record_run(*bad)  # type: ignore[arg-type]
        for i in range(5):
            meta.record_run("ladybug", "pass", note=str(i))
        recent = meta.list_runs(limit=3)
        assert [r["note"] for r in recent] == ["2", "3", "4"]
        for bad_limit in (0, -1, True, "3", 10_001):
            with pytest.raises(ValueError):
                meta.list_runs(limit=bad_limit)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="already connected"):
            meta.connect()
