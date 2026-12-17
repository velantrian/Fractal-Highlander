"""Windows device/ADS/illegal-char restore twins in the backup inventory.

The collision fold covered case, NFKC, backslash separators, trailing
dots/spaces and invisible glyphs, but a backup could still attest pairs
that cannot coexist as separate files on a Windows/NTFS restore:

- alternate-data-stream names: ``data.txt:evil`` is a stream of
  ``data.txt`` on NTFS, not a second file beside it;
- reserved device names with extensions: ``con.txt``/``con``,
  ``aux``/``aux.md``, ``com1``/``com1.txt`` all name the same device;
- Windows-illegal characters (``< > " | ? *``), which a sanitising
  restore rewrites to one placeholder, so ``a<b`` twins ``a>b``;
- ASCII/C1 control whitespace (tab, LF, CR, VT, NEL), which renders and
  sanitises as the plain space in ``a b.txt``.

A singleton hostile-looking name still inventories (it is intact on
this filesystem); only the colliding twin pair is refused, in the scan
and in a hand-written manifest alike.
"""
import hashlib
import json

import pytest

from core.backup_manifest import MANIFEST_NAME, inventory, verify_manifest


@pytest.mark.parametrize("names", [
    ["data.txt:evil", "data.txt"],     # ADS stream vs its host file
    ["a:b", "a:c"],                    # two streams of one host
    ["a:", "a"],                       # trailing-colon stream
    ["con.txt", "con"],
    ["aux", "aux.md"],
    ["com1", "com1.txt"],
    ["lpt9.txt", "LPT9"],
    ["nul", "nul.txt"],
    ["prn.md", "prn"],
    ["con .txt", "con"],               # space before the extension dot
    ["com¹", "com1.txt"],              # superscript folds to com1 (NFKC)
    ["conin$", "conin$.txt"],
    ["a<b.txt", "a>b.txt"],            # illegal chars sanitise alike
    ["a|b.txt", "a?b.txt"],
    ['a"b.txt', "a*b.txt"],
    ["a\tb.txt", "a b.txt"],           # control whitespace vs space
    ["a\nb.txt", "a b.txt"],
    ["a\rb.txt", "a b.txt"],
    ["a\x0bb.txt", "a b.txt"],
    ["a\x85b.txt", "a b.txt"],         # NEL
    ["a\x7fb.txt", "a b.txt"],         # DEL
])
def test_windows_restore_twin_paths_are_refused(tmp_path, names):
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    with pytest.raises(ValueError, match="collide"):
        inventory(tmp_path)


@pytest.mark.parametrize("name", [
    "data.txt:evil",   # singleton ADS-looking name is intact here
    "con.txt",
    "a<b.txt",
    "a\tb.txt",
    "12:30.txt",
    "console.txt",     # merely starts with a device name
    "com10.txt",       # only com0-com9 are reserved
    "auxiliary.md",
])
def test_singleton_hostile_looking_name_still_inventories(tmp_path, name):
    (tmp_path / name).write_bytes(b"x")
    result = inventory(tmp_path)
    assert [entry["path"] for entry in result["files"]] == [name]


def test_manifest_listing_device_ads_twins_is_malformed(tmp_path):
    (tmp_path / "data.txt").write_bytes(b"x")
    digest = hashlib.sha256(b"x").hexdigest()
    manifest = {
        "format": "fractal-backup-inventory-v1",
        "database_consistency": "NOT_VERIFIED",
        "restore": "NOT_VERIFIED",
        "directories": [],
        "files": [
            {"path": "data.txt", "bytes": 1, "sha256": digest},
            {"path": "con.txt", "bytes": 1, "sha256": digest},
            {"path": "con", "bytes": 1, "sha256": digest},
        ],
    }
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid or duplicate path"):
        verify_manifest(tmp_path)
