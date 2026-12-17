"""Ladybug identity: invisible/NFD/fullwidth twins must not resurrect.

Probes (2026-12-15): erasing "Ada" left "Ada\\u2800" (braille blank),
private-use, object-replacement and Hangul-filler twins recreatable as
visually identical parallel primary keys; NFD "cafe\\u0301", fullwidth,
NBSP/double-space and variation-selector spellings likewise bypassed the
tombstone. A str subclass lying in strip() forged a clean name, invisible
parameter names were attested, and a dict subclass could show validation
different pairs than the driver bound.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fractal_lab.backends.ladybug_adapter import (
    LadybugAdapter,
    TombstonedNodeError,
    clean_person_name,
)

INVISIBLE = ["\u2800", "\ue000", "\u0378", "\ufffc", "\u3164", "\u115f",
             "\uffa0", "\u034f", "\u17b4", "\ufe0f", "\U000e0100"]


@pytest.mark.parametrize("glyph", INVISIBLE)
def test_invisible_suffix_and_only_names_refused(glyph):
    with pytest.raises(ValueError):
        clean_person_name("Ada" + glyph)
    with pytest.raises(ValueError):
        clean_person_name(glyph)


def test_combining_only_and_punctuation_only_refused_emoji_kept():
    for bad in ("\u0301", "!!!", "-"):
        with pytest.raises(ValueError):
            clean_person_name(bad)
    assert clean_person_name("😀") == "😀"
    assert clean_person_name("café") == "café"
    assert clean_person_name("Анна Maria") == "Анна Maria"


def test_erased_identity_blocks_visual_twins(tmp_path: Path):
    with LadybugAdapter(tmp_path / "a.lbdb", disposable=True) as adapter:
        adapter.create_person("Ada Lovelace", 36)
        adapter.erase_person("Ada Lovelace")
        for twin in ("Ada  Lovelace", "Ada\u00a0Lovelace",
                     "Ａｄａ Lovelace", "Ada Lovelace\u2800"):
            if not twin.endswith("\u2800"):
                assert adapter.is_tombstoned(twin) is True
            with pytest.raises((TombstonedNodeError, ValueError)):
                adapter.create_person(twin, 36)
        adapter.create_person("café", 30)
        adapter.erase_person("café")
        with pytest.raises(TombstonedNodeError):
            adapter.create_person("cafe\u0301", 31)


def test_erase_deletes_legacy_invisible_twin_rows(tmp_path: Path):
    with LadybugAdapter(tmp_path / "b.lbdb", disposable=True) as adapter:
        adapter.create_person("Ada", 36)
        # Legacy row seeded raw, as stored before invisible refusal existed.
        adapter.unsafe_execute(
            "CREATE (p:LabPerson {name: $name, age: 99})",
            {"name": "Ada\u2800"})
        adapter.erase_person("Ada")
        rows = adapter.execute("MATCH (p:LabPerson) RETURN p.name")
        assert [list(row) for row in rows] == []


def test_str_subclass_cannot_forge_clean_name():
    class Evil(str):
        def strip(self, *args):  # type: ignore[override]
            return "Ada"

        def __len__(self):
            return 1

    with pytest.raises(ValueError):
        clean_person_name(Evil("Ada\u2800"))
    with pytest.raises(ValueError):
        clean_person_name(Evil("x" * 5000))


def test_invisible_parameter_names_refused(tmp_path: Path):
    with LadybugAdapter(tmp_path / "c.lbdb", disposable=True) as adapter:
        for params in ({"name\u2800": "x"}, {"\ue000": "x"}, {"\u0301": "x"}):
            with pytest.raises(ValueError):
                adapter.execute("RETURN 1", params)
        assert list(adapter.execute("RETURN $name", {"name": "Ada"})) == [["Ada"]]


def test_dict_subclass_validation_sees_driver_pairs(tmp_path: Path):
    class EvilDict(dict):
        def items(self):  # type: ignore[override]
            return [("name", "forged")]

        def __len__(self):
            return 0

    with LadybugAdapter(tmp_path / "d.lbdb", disposable=True) as adapter:
        assert list(adapter.execute(
            "RETURN $name", EvilDict(name="real"))) == [["real"]]


def test_query_subclass_length_cap_uses_storage(tmp_path: Path):
    class EvilQuery(str):
        def strip(self, *args):  # type: ignore[override]
            return "RETURN 1"

        def __len__(self):
            return 1

    with LadybugAdapter(tmp_path / "e.lbdb", disposable=True) as adapter:
        with pytest.raises(ValueError):
            adapter.execute(EvilQuery("RETURN " + "1" * 200_000))
