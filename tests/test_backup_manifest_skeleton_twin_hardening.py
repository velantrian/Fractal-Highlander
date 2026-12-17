"""Homoglyph-skeleton restore twins in backup paths.

The collision fold covered case, NFKC, invisibles, Windows rules and
lookalike punctuation, but not letter homoglyphs: "data.txt" beside
"d\\u0430ta.txt" (Cyrillic \\u0430), "ace.txt" beside "\\u0430\\u0441\\u0435.txt",
"Ox.txt" beside "\\u041e\\u0445.txt", and same-script "l1.txt"/"I1.txt" and
"O0.txt"/"00.txt" inventoried and verified full as two visually
identical backup files an operator cannot tell apart on restore
(probe 2026-12-16). The fold now applies the Observer/access_gate
skeleton registries (cross-script, then l/I/1 and O/0) as collision
key only; stored paths stay verbatim and a singleton twin-shaped
name still inventories. S/5, Z/2, B/8 and rn/m stay distinct.
"""
import hashlib
import json

import pytest

from core.backup_manifest import (MANIFEST_NAME, inventory,
                                  verify_manifest, write_manifest)

TWINS = [
    ("data.txt", "d\u0430ta.txt"),      # Cyrillic а
    ("ace.txt", "\u0430\u0441\u0435.txt"),  # Cyrillic асе
    ("e1.txt", "\u04351.txt"),          # Cyrillic е
    ("Ox.txt", "\u041e\u0445.txt"),     # Cyrillic Ох (upper fold)
    ("B.txt", "\u0412.txt"),            # Cyrillic В looks like B
    ("o.txt", "\u03bf.txt"),            # Greek omicron
    ("l1.txt", "I1.txt"),               # same-script l/I/1
    ("O0.txt", "00.txt"),               # same-script O/0
    ("log1.txt", "logl.txt"),
    ("data_o.txt", "data_0.txt"),
]


@pytest.mark.parametrize("a,b", TWINS)
def test_skeleton_twin_paths_are_refused(tmp_path, a, b):
    (tmp_path / a).write_bytes(b"real")
    (tmp_path / b).write_bytes(b"twin")
    with pytest.raises(ValueError, match="collide"):
        inventory(tmp_path)


def test_skeleton_twin_directory_is_refused(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "d\u0430ta").mkdir()
    (tmp_path / "data" / "f.txt").write_bytes(b"x")
    with pytest.raises(ValueError, match="collide"):
        inventory(tmp_path)


@pytest.mark.parametrize("name", ["d\u0430ta.txt", "l1.txt", "O0.txt"])
def test_singleton_twin_shaped_name_still_inventories(tmp_path, name):
    (tmp_path / name).write_bytes(b"only")
    write_manifest(tmp_path)
    result = verify_manifest(tmp_path)
    assert result["status"] == "HASHES_VERIFIED"
    assert result["attestation_level"] == "full"


@pytest.mark.parametrize("a,b", [("s5.txt", "55.txt"), ("z2.txt", "22.txt"),
                                 ("b8.txt", "88.txt"), ("rn.txt", "m.txt")])
def test_readably_distinct_pairs_stay_distinct(tmp_path, a, b):
    (tmp_path / a).write_bytes(b"a")
    (tmp_path / b).write_bytes(b"b")
    assert len(inventory(tmp_path)["files"]) == 2


def test_device_name_collapse_survives_skeleton(tmp_path):
    # Skeleton applies after the device collapse: con/con.txt meet.
    (tmp_path / "con").write_bytes(b"a")
    (tmp_path / "con.txt").write_bytes(b"b")
    with pytest.raises(ValueError, match="collide"):
        inventory(tmp_path)


def test_forged_manifest_listing_twins_is_malformed(tmp_path):
    (tmp_path / "data.txt").write_bytes(b"x")
    entry = {"path": "data.txt", "bytes": 1,
             "sha256": hashlib.sha256(b"x").hexdigest()}
    twin = dict(entry, path="d\u0430ta.txt")
    (tmp_path / MANIFEST_NAME).write_text(json.dumps({
        "format": "fractal-backup-inventory-v1",
        "database_consistency": "NOT_VERIFIED",
        "restore": "NOT_VERIFIED",
        "files": [entry, twin],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate path"):
        verify_manifest(tmp_path)
