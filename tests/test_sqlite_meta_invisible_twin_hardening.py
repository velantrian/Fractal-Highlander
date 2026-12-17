"""Invisible/blank twins must not mint parallel SQLite ledger identities.

``sqlite\\u2800`` renders exactly as ``sqlite``; before the fix every
blank/private-use/noncharacter suffix passed ``_clean_label``, an
invisible-only backend attested, a lying ``str`` subclass stored a
50k note past the 10k cap, and ``meta\\u2800.db`` opened a second
ledger file rendering as the honest one.
"""
from pathlib import Path

import pytest

from fractal_lab.backends.sqlite_meta import SqliteLabMeta, _clean_label

INVISIBLE = ["\u2800", "\ue000", "\ufdd0", "\ufffc", "\u115f", "\u1160",
             "\u3164", "\uffa0", "\u034f", "\u17b4", "\u17b5", "\ufe0f"]


@pytest.mark.parametrize("glyph", INVISIBLE)
def test_invisible_suffix_label_refused(glyph):
    with pytest.raises(ValueError):
        _clean_label(f"sqlite{glyph}", "backend")
    with pytest.raises(ValueError):
        _clean_label(f"ok{glyph}", "status")


@pytest.mark.parametrize("glyph", INVISIBLE + ["\u0301", "---", "..."])
def test_invisible_or_baseless_only_label_refused(glyph):
    with pytest.raises(ValueError):
        _clean_label(glyph, "backend")


def test_visible_labels_kept_and_nfc_folded():
    assert _clean_label("ladybug", "backend") == "ladybug"
    assert _clean_label("кириллица", "backend") == "кириллица"
    assert _clean_label("cafe\u0301", "backend") == "café"
    assert _clean_label("run-42_ok", "status") == "run-42_ok"


@pytest.mark.parametrize("glyph", INVISIBLE[:-1])  # VS16 kept in free text
def test_invisible_note_refused(tmp_path: Path, glyph):
    with SqliteLabMeta(tmp_path / "m.db") as meta:
        with pytest.raises(ValueError):
            meta.record_run("sqlite", "ok", f"note{glyph}")
        assert meta.list_runs() == []


def test_emoji_note_with_variation_selector_kept(tmp_path: Path):
    with SqliteLabMeta(tmp_path / "m.db") as meta:
        meta.record_run("sqlite", "ok", "сердце ❤️")
        assert meta.list_runs()[0]["note"] == "сердце ❤️"


class _LyingStr(str):
    def strip(self, *a):  # noqa: ANN002
        return "sqlite"

    def __len__(self):
        return 3


def test_lying_str_subclass_cannot_forge_label_or_note(tmp_path: Path):
    with pytest.raises(ValueError):
        _clean_label(_LyingStr("evil\u2800" * 100), "backend")
    with SqliteLabMeta(tmp_path / "m.db") as meta:
        with pytest.raises(ValueError):
            meta.record_run("sqlite", "ok", _LyingStr("x" * 50_000))
        assert meta.list_runs() == []


@pytest.mark.parametrize("glyph", INVISIBLE[:-1])
def test_invisible_path_twin_refused(tmp_path: Path, glyph):
    with pytest.raises(ValueError):
        SqliteLabMeta(tmp_path / f"meta{glyph}.db")
    with pytest.raises(ValueError):
        SqliteLabMeta(str(tmp_path / f"{glyph}.db"))


def test_honest_roundtrip_unchanged(tmp_path: Path):
    with SqliteLabMeta(tmp_path / "meta.db") as meta:
        assert meta.record_run("ladybug", "pass", "smoke") == 1
        rows = meta.list_runs()
        assert rows[0]["backend"] == "ladybug"
        assert rows[0]["status"] == "pass"
