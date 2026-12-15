"""Residual backup-manifest holes: directory-swap TOCTOU, unattested file
mode, and decoder crashes on hostile manifests.

The scan used to list directories by path: a directory swapped for a
symlink after being seen redirected the inventory outside the backup
root, and the outside files were recorded under inside names. Permission
bits were not recorded at all, so a backup file made world-writable still
verified as intact. A deeply nested manifest crashed the verifier with
RecursionError instead of a clean refusal.
"""
import json
import os
import shutil

import pytest

import core.backup_manifest as bm
from core.backup_manifest import MANIFEST_NAME, inventory, verify_manifest, write_manifest


def test_directory_swapped_for_symlink_mid_scan_cannot_escape_root(tmp_path, monkeypatch):
    (tmp_path / "a.txt").write_bytes(b"A")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "inner.txt").write_bytes(b"INNER")
    outside = tmp_path.parent / "outside-secret"
    outside.mkdir(exist_ok=True)
    (outside / "secret.txt").write_bytes(b"SECRET")

    real_digest = bm._digest
    swapped = []

    def swapping_digest(path, expected, **kwargs):
        result = real_digest(path, expected, **kwargs)
        if not swapped:
            swapped.append(True)
            shutil.rmtree(sub)
            os.symlink(outside, sub)
        return result

    monkeypatch.setattr(bm, "_digest", swapping_digest)
    with pytest.raises(ValueError, match="symlink|changed"):
        inventory(tmp_path)


def test_file_mode_is_attested_and_legacy_entries_still_verify(tmp_path):
    target = tmp_path / "db.dump"
    target.write_bytes(b"snapshot")
    os.chmod(target, 0o600)
    write_manifest(tmp_path)
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"

    os.chmod(target, 0o777)
    with pytest.raises(ValueError, match="modified"):
        verify_manifest(tmp_path)

    # A legacy entry without "mode" still checks the hash (and only it).
    os.chmod(target, 0o777)
    path = tmp_path / MANIFEST_NAME
    saved = json.loads(path.read_text(encoding="utf-8"))
    for entry in saved["files"]:
        entry.pop("mode", None)
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"
    target.write_bytes(b"tampered!")
    with pytest.raises(ValueError, match="modified"):
        verify_manifest(tmp_path)


@pytest.mark.parametrize("bad_mode", ["420", True, -1, 0o10000, 0.5, None])
def test_malformed_mode_is_not_reported_as_modified_file(tmp_path, bad_mode):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    write_manifest(tmp_path)
    path = tmp_path / MANIFEST_NAME
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["files"][0]["mode"] = bad_mode
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="malformed") as exc:
        verify_manifest(tmp_path)
    assert "modified" not in str(exc.value)


def test_deeply_nested_manifest_is_refused_not_a_crash(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    write_manifest(tmp_path)
    (tmp_path / MANIFEST_NAME).write_text("[" * 100_000 + "]" * 100_000,
                                         encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        verify_manifest(tmp_path)


def test_overlong_integer_in_manifest_is_refused_cleanly(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"hello")
    write_manifest(tmp_path)
    path = tmp_path / MANIFEST_NAME
    raw = path.read_text(encoding="utf-8").replace(
        '"bytes": 5', '"bytes": 1' + "0" * 5000)
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        verify_manifest(tmp_path)


def test_nested_directories_and_files_still_inventory(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    deep = tmp_path / "a" / "b" / "c"
    deep.mkdir(parents=True)
    (deep / "wal.log").write_bytes(b"wal")
    (tmp_path / "empty").mkdir()
    inv = inventory(tmp_path)
    assert [f["path"] for f in inv["files"]] == ["a/b/c/wal.log", "db.dump"]
    assert inv["directories"] == ["a", "a/b", "a/b/c", "empty"]
    write_manifest(tmp_path)
    assert verify_manifest(tmp_path)["files"] == 2
