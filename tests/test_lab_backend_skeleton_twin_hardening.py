"""Lab backend skeleton twins (2026-12-16 probe).

The lab identity surfaces saw Cyrillic/Latin mixing only: Greek,
Cherokee and Coptic "Ada" twins were created beside the honest
Ladybug node, erasing "Al"/"Bo" left "A1"/"B0" recreatable (l/1,
O/0), BackendInfo attested "lаdybug"/"Ιadybug" as smoke-tested, and
the SQLite ledger accepted "sqlιte"/"οk" as parallel partitions.
Fix: shared mixed-Latin-token guard + skeleton identity key in
fractal_lab.backends.base; ledger refuses a second twin spelling.
Pure rare-script whole-token respellings stay a documented residual.
"""

from __future__ import annotations

import pytest

from fractal_lab.backends.base import (
    BackendInfo,
    ValidationStatus,
    has_mixed_latin_token,
    skeleton_key,
)
from fractal_lab.backends.ladybug_adapter import LadybugAdapter, clean_person_name
from fractal_lab.backends.sqlite_meta import SqliteLabMeta, _clean_label


def test_mixed_latin_token_guard():
    for bad in ("Αda", "Adα", "lаdybug", "Ιadybug", "sqlιte", "οk",
                "Ꭺda", "Ⲁda", "AdaВелан"):
        assert has_mixed_latin_token(bad), bad
    for ok in ("Ada", "café", "Łukasz", "naïve", "Велан",
               "Αλέξανδρος", "Ada Велан", "Ada-Велан", "run-42_ok", "S5",
               "Ada\U00013443", "Ada\u674e"):
        assert not has_mixed_latin_token(ok), ok


def test_skeleton_key_folds_twins_keeps_distinct():
    assert skeleton_key("Ada") == skeleton_key("Аda") == skeleton_key("Αda")
    assert skeleton_key("Al") == skeleton_key("A1") == skeleton_key("AI")
    assert skeleton_key("Bo") == skeleton_key("B0")
    assert skeleton_key("S5") != skeleton_key("55")
    assert skeleton_key("burn") != skeleton_key("bum")
    assert skeleton_key("clear") != skeleton_key("dear")


def test_backend_info_refuses_twin_name():
    for name in ("lаdybug", "Ιadybug", "ladybugο", "Ꭺdybug"):
        with pytest.raises(ValueError):
            BackendInfo(name=name, role="graph",
                        status=ValidationStatus.SMOKE_TESTED)
    info = BackendInfo(name="ladybug", role="graph (лаборатория)",
                       status=ValidationStatus.SMOKE_TESTED)
    assert info.name == "ladybug"


def test_sqlite_label_and_ledger_twin_refusal(tmp_path):
    for label in ("sqlιte", "οk", "Ιadybug"):
        with pytest.raises(ValueError):
            _clean_label(label, "backend")
    assert _clean_label("кириллица", "backend") == "кириллица"
    with SqliteLabMeta(tmp_path / "meta.db") as meta:
        assert meta.record_run("sqlite", "ok") == 1
        assert meta.record_run("sqlite", "ok") == 2  # same spelling fine
        with pytest.raises(ValueError):
            meta.record_run("SQLite", "ok")  # case twin partition
        with pytest.raises(ValueError):
            meta.record_run("sql1te", "ok")  # l/1 twin partition
        with pytest.raises(ValueError):
            meta.record_run("ladybug", "0k")  # O/0 status twin
        assert meta.record_run("ladybug", "pass") == 3


def test_ladybug_twin_duplicate_and_resurrection(tmp_path):
    adapter = LadybugAdapter(tmp_path / "g.db", disposable=True)
    adapter.connect()
    try:
        adapter.create_person("Ada", 36)
        for twin in ("Αda", "Adα", "Ꭺda", "Ⲁda"):
            with pytest.raises(ValueError):
                adapter.create_person(twin, 99)
        adapter.erase_person("Ada")
        with pytest.raises(Exception):
            adapter.create_person("Αda", 99)
        adapter.create_person("Al", 1)
        adapter.erase_person("Al")
        with pytest.raises(Exception):
            adapter.create_person("A1", 2)
        adapter.create_person("Bo", 1)
        adapter.erase_person("Bo")
        with pytest.raises(Exception):
            adapter.create_person("B0", 2)
        # Honest controls stay distinct and legal.
        adapter.create_person("S5", 3)
        adapter.create_person("55", 4)
        adapter.create_person("burn", 5)
        adapter.create_person("bum", 6)
        assert clean_person_name("Αλέξανδρος") == "Αλέξανδρος"
        assert clean_person_name("Ada Велан") == "Ada Велан"
    finally:
        adapter.close()


def test_ladybug_legacy_twin_row_dies_with_honest(tmp_path):
    adapter = LadybugAdapter(tmp_path / "g.db", disposable=True)
    adapter.connect()
    try:
        adapter.create_person("Ada", 36)
        # Legacy twin stored before the guard refused it.
        adapter.unsafe_execute(
            "CREATE (p:LabPerson {name: $name, age: 99})",
            parameters={"name": "Αda"},
        )
        adapter.erase_person("Ada")
        rows = list(adapter.execute("MATCH (p:LabPerson) RETURN p.name"))
        assert rows == []
        assert adapter.is_tombstoned("Ada")
    finally:
        adapter.close()
