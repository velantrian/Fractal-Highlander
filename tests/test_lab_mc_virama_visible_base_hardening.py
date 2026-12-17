"""Mc-virama/Me twins and currency phantoms in the Ladybug+SQLite lab.

Nine Mc viramas/musical stems and Me enclosing marks rendered as
nothing on a Latin base: erased ``Ada`` resurrected as ``Ada``+virama
past its tombstone, ``ladybug``+virama minted a parallel SQLite ledger
partition, invisible-suffix paths opened twin database files, and
``$``/``€`` (Sc) attested phantom persons/runs because S counted as a
visible base.
"""

import pytest

from fractal_lab.backends.ladybug_adapter import (
    LadybugAdapter,
    TombstonedNodeError,
    clean_person_name,
)
from fractal_lab.backends.sqlite_meta import SqliteLabMeta

VIRAMAS = [
    "\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
    "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d",
]
ME_MARKS = ["\u20dd", "\u20de"]
PHANTOMS = ["$", "€", "£", "...", "---"]


@pytest.mark.parametrize("glyph", VIRAMAS + ME_MARKS)
def test_person_name_invisible_twin_refused(glyph):
    with pytest.raises(ValueError):
        clean_person_name("Ada" + glyph)
    with pytest.raises(ValueError):
        clean_person_name(glyph + "Ada")


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_person_name_phantom_refused(phantom):
    with pytest.raises(ValueError):
        clean_person_name(phantom)


@pytest.mark.parametrize("glyph", VIRAMAS + ME_MARKS)
def test_erased_identity_not_resurrected_by_twin(tmp_path, glyph):
    adapter = LadybugAdapter(tmp_path / "t.db", disposable=True)
    adapter.connect()
    try:
        adapter.create_person("Ada", 36)
        adapter.erase_person("Ada")
        with pytest.raises((ValueError, TombstonedNodeError)):
            adapter.create_person("Ada" + glyph, 36)
    finally:
        adapter.close()


def test_legacy_virama_twin_row_erased_with_honest_name(tmp_path):
    adapter = LadybugAdapter(tmp_path / "t.db", disposable=True)
    adapter.connect()
    try:
        adapter.create_person("Ada", 36)
        # Legacy row stored before clean_person_name refused the twin.
        adapter.unsafe_execute(
            "CREATE (p:LabPerson {name: $name, age: 36})",
            parameters={"name": "Ada\ua9c0"},
        )
        adapter.erase_person("Ada")
        rows = adapter.execute("MATCH (p:LabPerson) RETURN p.name")
        assert [row[0] for row in rows] == []
        assert adapter.is_tombstoned("Ada")
    finally:
        adapter.close()


@pytest.mark.parametrize("suffix", ["\u2800", "\ua9c0", "\u20dd", "\ufe0f"])
def test_ladybug_invisible_path_refused(tmp_path, suffix):
    with pytest.raises(ValueError):
        LadybugAdapter(tmp_path / f"graph{suffix}.db")


@pytest.mark.parametrize("glyph", VIRAMAS + ME_MARKS)
def test_sqlite_label_twin_refused(tmp_path, glyph):
    meta = SqliteLabMeta(tmp_path / "m.db")
    meta.connect()
    try:
        with pytest.raises(ValueError):
            meta.record_run("ladybug" + glyph, "ok")
        with pytest.raises(ValueError):
            meta.record_run("ladybug", "ok" + glyph)
        with pytest.raises(ValueError):
            meta.record_run("ladybug", "ok", note="hi" + glyph)
    finally:
        meta.close()


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_sqlite_phantom_label_refused(tmp_path, phantom):
    meta = SqliteLabMeta(tmp_path / "m.db")
    meta.connect()
    try:
        with pytest.raises(ValueError):
            meta.record_run(phantom, "ok")
        with pytest.raises(ValueError):
            meta.record_run("ladybug", phantom)
    finally:
        meta.close()


@pytest.mark.parametrize("suffix", ["\u2800", "\ua9c0", "\u20dd", "\ufe0f"])
def test_sqlite_invisible_path_refused(tmp_path, suffix):
    with pytest.raises(ValueError):
        SqliteLabMeta(tmp_path / f"meta{suffix}.db")


def test_visible_names_and_labels_stay_legal(tmp_path):
    for name in ["Ada\u093e", "café", "Велан", "☀", "42", "$100"]:
        assert clean_person_name(name) == name
    meta = SqliteLabMeta(tmp_path / "m.db")
    meta.connect()
    try:
        meta.record_run("ladybug", "ok", note="сердце ❤️ $100 ☀")
        assert meta.list_runs()[0]["note"] == "сердце ❤️ $100 ☀"
    finally:
        meta.close()
