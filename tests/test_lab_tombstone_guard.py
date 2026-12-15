"""AC/AD/AF/AG probes: guarded tombstone API in the Ladybug lab adapter.

AC: create -> erase -> guarded create refuses, other names still work,
repeat erase is idempotent. AD: raw MERGE is refused by the read-only
execute() gate (was strict xfail, same gap as raw CREATE in AB). AF/AG: the
tombstone lives in the DB file, so reopening through a symlink or a
hardlink does not shed it.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from fractal_lab.backends.ladybug_adapter import (
    LadybugAdapter,
    TombstonedNodeError,
    UnsafeRawWriteError,
)


def _names(adapter: LadybugAdapter) -> list[str]:
    rows = adapter.execute("MATCH (p:LabPerson) RETURN p.name ORDER BY p.name")
    return [row[0] for row in rows]


def test_guarded_create_refuses_tombstoned_name(tmp_path: Path):
    with LadybugAdapter(tmp_path / "guard.lbdb", disposable=True) as adapter:
        adapter.create_person("Gone", 7)
        adapter.create_person("Kept", 8)
        adapter.erase_person("Gone")
        assert _names(adapter) == ["Kept"]
        assert adapter.is_tombstoned("Gone") is True
        with pytest.raises(TombstonedNodeError):
            adapter.create_person("Gone", 7)
        assert _names(adapter) == ["Kept"]
        # Repeat erase: idempotent, single tombstone, no raise.
        adapter.erase_person("Gone")
        rows = adapter.execute(
            "MATCH (t:LabTombstone {name: 'Gone'}) RETURN t.name"
        )
        assert [row[0] for row in rows] == ["Gone"]
        # A different name is unaffected.
        adapter.create_person("New", 1)
        assert _names(adapter) == ["Kept", "New"]


def test_raw_merge_cannot_resurrect_tombstoned_node(tmp_path: Path):
    with LadybugAdapter(tmp_path / "raw.lbdb", disposable=True) as adapter:
        adapter.create_person("Gone", 7)
        adapter.erase_person("Gone")
        with pytest.raises(UnsafeRawWriteError):
            adapter.execute("MERGE (p:LabPerson {name: 'Gone', age: 7})")
        assert _names(adapter) == [], "erased node must stay absent after raw MERGE"


def _seed_erased(path: Path) -> None:
    with LadybugAdapter(path, disposable=True) as adapter:
        adapter.create_person("Gone", 7)
        adapter.erase_person("Gone")


def test_tombstone_survives_symlink_reopen(tmp_path: Path):
    db = tmp_path / "orig.lbdb"
    _seed_erased(db)
    link = tmp_path / "link.lbdb"
    link.symlink_to(db)
    with LadybugAdapter(link) as adapter:
        assert adapter.is_tombstoned("Gone") is True
        with pytest.raises(TombstonedNodeError):
            adapter.create_person("Gone", 7)


def test_tombstone_survives_hardlink_reopen(tmp_path: Path):
    db = tmp_path / "orig.lbdb"
    _seed_erased(db)
    link = tmp_path / "hard.lbdb"
    os.link(db, link)
    with LadybugAdapter(link) as adapter:
        assert adapter.is_tombstoned("Gone") is True
        with pytest.raises(TombstonedNodeError):
            adapter.create_person("Gone", 7)
