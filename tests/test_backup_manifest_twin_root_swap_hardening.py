"""Residual backup-manifest holes: restore-twin paths, a lying root
string, and root-swap redirection of the manifest write.

The collision fold was NFC+casefold only, so ``a.txt``/``a.txt.``,
``b.txt``/``b.txt ``, ``d\\e.txt``/``d/e.txt``, fullwidth and invisible
(ZWJ/VS) twins all inventoried and attested, though they cannot coexist
on a Windows or normalising restore. A manifest listing such twins was
reported as a backup mismatch instead of malformed. A ``str`` subclass
lying in ``encode()`` redirected the root to another directory, and
swapping the root for a symlink during ``write_manifest`` landed the
manifest in the symlink target.
"""
import hashlib
import json
import os

import pytest

import core.backup_manifest as bm
from core.backup_manifest import MANIFEST_NAME, inventory, verify_manifest, write_manifest


@pytest.mark.parametrize("names", [
    ["a.txt", "a.txt."],
    ["b.txt", "b.txt "],
    ["d\\e.txt", "d/e.txt"],
    ["ａ.txt", "a.txt"],            # fullwidth twin (NFKC)
    ["a‍.txt", "a.txt"],            # ZWJ invisible twin
    ["a️.txt", "a.txt"],            # variation-selector twin
    ["sub", "SUB."],                # directory twins, trailing dot
])
def test_restore_twin_paths_are_refused_not_attested(tmp_path, names):
    for name in names:
        path = tmp_path / name
        if name in ("sub", "SUB."):
            path.mkdir()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
    with pytest.raises(ValueError, match="collide"):
        inventory(tmp_path)
    with pytest.raises(ValueError, match="collide"):
        write_manifest(tmp_path)
    assert not (tmp_path / MANIFEST_NAME).exists()


def test_singleton_hostile_looking_names_still_inventory(tmp_path):
    # No twin, no refusal: these are intact on this filesystem and a
    # legitimate Linux backup may carry them.
    (tmp_path / "12:30.log").write_bytes(b"x")
    (tmp_path / "CON").write_bytes(b"y")
    write_manifest(tmp_path)
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"


def _saved_manifest(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    write_manifest(tmp_path)
    path = tmp_path / MANIFEST_NAME
    return path, json.loads(path.read_text(encoding="utf-8"))


def _entry(name):
    return {"path": name, "bytes": 1,
            "sha256": hashlib.sha256(b"x").hexdigest(), "mode": 0o644}


@pytest.mark.parametrize("mutate", [
    # Twin file entries the scan could never have produced.
    lambda s: s.update(files=[_entry("a.txt"), _entry("a.txt.")]),
    lambda s: s.update(files=[_entry("d\\e.txt"), _entry("d/e.txt")]),
    lambda s: s.update(files=[_entry("ａ.txt"), _entry("a.txt")]),
    # Directory where a file is, and vice versa.
    lambda s: s.update(directories=["db.dump"]),
    lambda s: s.update(directories=["Sub", "sub."]),
    # Paths under a file entry are structurally impossible.
    lambda s: s.update(files=[_entry("a"), _entry("a/b.txt")]),
    lambda s: s.update(files=[_entry("a")], directories=["a/b"]),
])
def test_twin_manifest_is_malformed_not_a_mismatch(tmp_path, mutate):
    path, saved = _saved_manifest(tmp_path)
    mutate(saved)
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="malformed|invalid") as exc:
        verify_manifest(tmp_path)
    assert "mismatch" not in str(exc.value)


def test_lying_str_subclass_cannot_redirect_root(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")

    class EvilBytes(bytes):
        def decode(self, *args, **kwargs):
            return "/etc"

    class EvilStr(str):
        def encode(self, *args, **kwargs):
            return EvilBytes(b"/etc")

    class EvilPath(os.PathLike):
        def __fspath__(self):
            return EvilStr(str(tmp_path))

    for bad in (EvilStr(str(tmp_path)), EvilPath()):
        with pytest.raises(TypeError, match="must be a path"):
            inventory(bad)
        with pytest.raises(TypeError, match="must be a path"):
            write_manifest(bad)
    assert not (tmp_path / MANIFEST_NAME).exists()
    # Plain str and Path callers are unaffected.
    write_manifest(str(tmp_path))
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"


def test_root_swapped_for_symlink_mid_write_cannot_redirect_manifest(
        tmp_path, monkeypatch):
    root = tmp_path / "backup"
    root.mkdir()
    (root / "db.dump").write_bytes(b"snapshot")
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_bytes(b"keep")

    real_scan = bm._scan
    swapped = []

    def swapping_scan(scan_root, root_fd=None):
        result = real_scan(scan_root, root_fd)
        if not swapped:
            swapped.append(True)
            root.rename(tmp_path / "backup-real")
            root.symlink_to(victim, target_is_directory=True)
        return result

    monkeypatch.setattr(bm, "_scan", swapping_scan)
    write_manifest(root)
    # The manifest landed in the pinned real backup directory, never in
    # the symlink target the root path now points at.
    assert not (victim / MANIFEST_NAME).exists()
    assert (tmp_path / "backup-real" / MANIFEST_NAME).exists()
    assert verify_manifest(tmp_path / "backup-real")["status"] == "HASHES_VERIFIED"


def test_manifest_is_written_owner_only(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    path = write_manifest(tmp_path)
    assert path.stat().st_mode & 0o777 == 0o600
