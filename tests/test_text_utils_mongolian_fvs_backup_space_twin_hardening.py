"""Mongolian free variation selectors and space-like path twins.

U+180B-U+180D/U+180F are assigned Mn default-ignorable glyphs: they
render as nothing, exactly like U+180E and the variation selectors the
centre already strips. The centre missed them, so "velan memory"+FVS
fingerprinted as a different episode and "a"+FVS+".txt" inventoried
beside "a.txt" as a distinct backup file. Likewise U+1680 (Ogham
space, the one Zs NFKC does not fold) and U+2028/U+2029 (line/paragraph
separators) minted path twins of the plain-space name, while every
other Zs twin was already refused via its NFKC space fold.
"""
import hashlib
import json

import pytest

from core.backup_manifest import MANIFEST_NAME, inventory, verify_manifest, write_manifest
from core.text_utils import fingerprint, normalize_text, strip_invisible_glyphs

FVS = ["\u180b", "\u180c", "\u180d", "\u180f"]
SPACE_LIKE = ["\u1680", "\u2028", "\u2029"]


@pytest.mark.parametrize("glyph", FVS)
def test_mongolian_fvs_is_not_a_fingerprint_twin(glyph):
    assert fingerprint("velan memory" + glyph) == fingerprint("velan memory")
    assert normalize_text("velan" + glyph + "memory") == "velanmemory"
    assert strip_invisible_glyphs("a" + glyph + ".txt") == "a.txt"


@pytest.mark.parametrize("glyph", FVS)
def test_backup_fvs_twin_paths_are_refused(tmp_path, glyph):
    (tmp_path / "a.txt").write_bytes(b"x")
    (tmp_path / ("a" + glyph + ".txt")).write_bytes(b"y")
    with pytest.raises(ValueError, match="collide"):
        inventory(tmp_path)
    with pytest.raises(ValueError, match="collide"):
        write_manifest(tmp_path)
    assert not (tmp_path / MANIFEST_NAME).exists()


@pytest.mark.parametrize("glyph", SPACE_LIKE)
def test_backup_space_like_twin_paths_are_refused(tmp_path, glyph):
    (tmp_path / "a .txt").write_bytes(b"x")
    (tmp_path / ("a" + glyph + ".txt")).write_bytes(b"y")
    with pytest.raises(ValueError, match="collide"):
        inventory(tmp_path)


@pytest.mark.parametrize("glyph", SPACE_LIKE)
def test_backup_trailing_space_like_twin_is_refused(tmp_path, glyph):
    # Windows strips trailing spaces; a trailing space-like glyph is the
    # same restore twin the plain-space fold already refuses.
    (tmp_path / "a.txt").write_bytes(b"x")
    (tmp_path / ("a.txt" + glyph)).write_bytes(b"y")
    with pytest.raises(ValueError, match="collide"):
        inventory(tmp_path)


def test_singleton_fvs_and_space_like_names_still_inventory(tmp_path):
    # No twin, no refusal: intact on this filesystem.
    (tmp_path / "a\u180b.txt").write_bytes(b"x")
    (tmp_path / "b\u1680.txt").write_bytes(b"y")
    write_manifest(tmp_path)
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"


def test_manifest_listing_fvs_or_space_twins_is_malformed(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    write_manifest(tmp_path)
    path = tmp_path / MANIFEST_NAME
    saved = json.loads(path.read_text(encoding="utf-8"))

    def entry(name):
        return {"path": name, "bytes": 1,
                "sha256": hashlib.sha256(b"x").hexdigest(), "mode": 0o644}

    for names in (["a.txt", "a\u180f.txt"], ["a .txt", "a\u2028.txt"]):
        saved["files"] = [entry(n) for n in names]
        saved["directories"] = []
        path.write_text(json.dumps(saved), encoding="utf-8")
        with pytest.raises(ValueError, match="malformed|invalid") as exc:
            verify_manifest(tmp_path)
        assert "mismatch" not in str(exc.value)


def test_honest_text_stays_distinct():
    assert fingerprint("velan memory") != fingerprint("velan memories")
    assert normalize_text("café Велан") == "café велан"
    assert strip_invisible_glyphs("data-2026.txt") == "data-2026.txt"
