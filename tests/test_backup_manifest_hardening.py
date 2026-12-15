import json
import os

import pytest

import core.backup_manifest as bm
from core.backup_manifest import MANIFEST_NAME, inventory, verify_manifest, write_manifest


def test_same_named_file_in_subdirectory_is_backup_data(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / MANIFEST_NAME).write_bytes(b"real data, not a manifest")
    assert [f["path"] for f in inventory(tmp_path)["files"]] == [
        "db.dump", f"sub/{MANIFEST_NAME}"]
    write_manifest(tmp_path)
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"
    (sub / MANIFEST_NAME).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="inventory mismatch"):
        verify_manifest(tmp_path)
    (sub / MANIFEST_NAME).unlink()
    with pytest.raises(ValueError, match="inventory mismatch"):
        verify_manifest(tmp_path)


def test_special_files_abort_instead_of_being_skipped(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(ValueError, match="special files"):
        inventory(tmp_path)
    with pytest.raises(ValueError, match="special files"):
        write_manifest(tmp_path)
    assert not (tmp_path / MANIFEST_NAME).exists()


def test_empty_directories_are_recorded_and_verified(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    (tmp_path / "empty" / "nested").mkdir(parents=True)
    write_manifest(tmp_path)
    result = verify_manifest(tmp_path)
    assert result["directories"] == 2
    (tmp_path / "empty" / "nested").rmdir()
    with pytest.raises(ValueError, match="directories"):
        verify_manifest(tmp_path)


def test_legacy_manifest_without_directories_still_verifies_files(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    write_manifest(tmp_path)
    manifest = tmp_path / MANIFEST_NAME
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    del saved["directories"]
    manifest.write_text(json.dumps(saved), encoding="utf-8")
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"
    (tmp_path / "db.dump").write_bytes(b"tampered!")
    with pytest.raises(ValueError, match="inventory mismatch"):
        verify_manifest(tmp_path)


@pytest.mark.parametrize("payload", ['["not", "a", "dict"]', '"a string"', "42", "{broken"])
def test_malformed_manifest_is_value_error_not_crash(tmp_path, payload):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    (tmp_path / MANIFEST_NAME).write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        verify_manifest(tmp_path)


def test_manifest_claiming_verified_restore_is_rejected(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    write_manifest(tmp_path)
    manifest = tmp_path / MANIFEST_NAME
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    saved["restore"] = "VERIFIED"
    manifest.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="claims verification"):
        verify_manifest(tmp_path)


def test_missing_manifest_and_bad_directory_types(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    with pytest.raises(ValueError, match="manifest not found"):
        verify_manifest(tmp_path)
    assert inventory(str(tmp_path))["files"]  # str paths accepted
    with pytest.raises(TypeError):
        inventory(123)


def test_case_colliding_paths_are_rejected(tmp_path):
    (tmp_path / "DB.dump").write_bytes(b"a")
    (tmp_path / "db.dump").write_bytes(b"b")
    with pytest.raises(ValueError, match="collide"):
        inventory(tmp_path)


def test_differently_cased_manifest_name_is_rejected(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    (tmp_path / MANIFEST_NAME.upper()).write_bytes(b"data")
    with pytest.raises(ValueError, match="collide"):
        inventory(tmp_path)


def test_file_changing_during_inventory_aborts(tmp_path, monkeypatch):
    target = tmp_path / "db.dump"
    target.write_bytes(b"x" * 100)
    real_digest = bm._digest

    def shrinking_digest(path, expected, **kwargs):
        path.write_bytes(b"y" * 5)
        return real_digest(path, expected, **kwargs)

    monkeypatch.setattr(bm, "_digest", shrinking_digest)
    with pytest.raises(ValueError, match="changed while being inventoried"):
        inventory(tmp_path)


def test_recorded_bytes_equal_hashed_bytes(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"x" * 12345)
    entry = inventory(tmp_path)["files"][0]
    assert entry["bytes"] == 12345


def test_write_manifest_is_atomic_and_leaves_no_tmp(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    write_manifest(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["db.dump", MANIFEST_NAME]
    with pytest.raises(FileExistsError):
        write_manifest(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["db.dump", MANIFEST_NAME]
