"""Lab Ogham-space twins (2026-12-17 probe).

U+1680 OGHAM SPACE MARK is category Zs but survives NFKC (every other
Zs folds to a plain space), so it minted twin lab identities beside
the honest ASCII-space spelling: SQLite recorded both "a b" and
"a\\u1680b" as distinct backend partitions, BackendInfo accepted a
twin role, clean_person_name stored a twin person spelling, and both
lab database paths accepted it -- plus a newline, forging log lines
wherever the path is printed. Identity fields refuse non-ASCII Zs
and path controls now; prose notes and plain ASCII spaces stay legal.
"""
import pytest

from fractal_lab.backends.base import BackendInfo, ValidationStatus
from fractal_lab.backends.ladybug_adapter import LadybugAdapter, clean_person_name
from fractal_lab.backends.sqlite_meta import SqliteLabMeta, _clean_label

OGHAM = "\u1680"
ZS_TWINS = [OGHAM, "\u00a0", "\u2003", "\u202f", "\u3000"]


@pytest.mark.parametrize("glyph", ZS_TWINS)
def test_sqlite_label_space_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_label(f"a{glyph}b", "backend")
    with pytest.raises(ValueError):
        _clean_label(f"ok{glyph}now", "status")


def test_sqlite_record_ogham_twin_refused(tmp_path):
    meta = SqliteLabMeta(tmp_path / "meta.db")
    meta.connect()
    try:
        assert meta.record_run("a b", "ok") == 1
        with pytest.raises(ValueError):
            meta.record_run(f"a{OGHAM}b", "ok")
        assert [r["backend"] for r in meta.list_runs()] == ["a b"]
    finally:
        meta.close()


@pytest.mark.parametrize("glyph", ZS_TWINS)
def test_person_name_space_twin_refused(glyph):
    with pytest.raises(ValueError):
        clean_person_name(f"Ada{glyph}Lovelace")


def test_backend_info_role_space_twin_refused():
    with pytest.raises(ValueError):
        BackendInfo(name="future", role=f"graph{OGHAM}store",
                    status=ValidationStatus.NOT_CLAIMED)
    with pytest.raises(ValueError):
        BackendInfo(name=f"lady{OGHAM}bug", role="graph",
                    status=ValidationStatus.NOT_CLAIMED)


@pytest.mark.parametrize("bad", [f"meta{OGHAM}.db", "meta\nFORGED.db",
                                 "meta\t.db", "meta\x00.db"])
def test_lab_database_path_twins_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        SqliteLabMeta(tmp_path / bad)
    with pytest.raises(ValueError):
        LadybugAdapter(tmp_path / bad)


def test_erasure_lookup_folds_space_twin_but_create_refuses(tmp_path):
    # Writing the twin spelling is refused, but asking/erasing by a
    # respelled space must still find the honest identity.
    with LadybugAdapter(tmp_path / "a.lbdb", disposable=True) as adapter:
        adapter.create_person("Ada Lovelace", 36)
        with pytest.raises(ValueError):
            adapter.create_person(f"Ada{OGHAM}Lovelace", 36)
        adapter.erase_person(f"Ada{OGHAM}Lovelace")
        assert adapter.is_tombstoned("Ada Lovelace") is True
        assert adapter.is_tombstoned("Ada\u00a0Lovelace") is True
        with pytest.raises(Exception):
            adapter.create_person("Ada Lovelace", 36)


def test_honest_space_spellings_stay_legal(tmp_path):
    assert _clean_label("a b", "backend") == "a b"
    assert clean_person_name("Ada Lovelace") == "Ada Lovelace"
    assert clean_person_name("Анна Maria") == "Анна Maria"
    info = BackendInfo(name="ladybug", role="graph store",
                       status=ValidationStatus.SMOKE_TESTED,
                       notes=f"ogham{OGHAM}prose stays legal")
    assert info.name == "ladybug"
    assert SqliteLabMeta(tmp_path / "my meta.db").path.name == "my meta.db"
    assert LadybugAdapter(tmp_path / "my graph.db").path.name == "my graph.db"
