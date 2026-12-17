"""Directory/root/manifest permission modes are attested like file modes.

Probed 2026-12-16: file modes were recorded, but chmod 777 on a backup
subdirectory, chmod 777 on the root, or chmod 666 on the manifest itself
still verified HASHES_VERIFIED. A directory quietly made world-writable
lets anyone swap backup files inside it, so its mode is part of the
inventory. Manifests written before these keys existed have none of
them; verification of those checks hashes only, as with legacy file
entries without ``mode``.
"""
import json
import os
import stat

import pytest

from core.backup_manifest import MANIFEST_NAME, inventory, verify_manifest, write_manifest


def _backup(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    sub = tmp_path / "wal"
    sub.mkdir()
    (sub / "0001.log").write_bytes(b"wal")
    empty = tmp_path / "empty"
    empty.mkdir()
    os.chmod(sub, 0o750)
    os.chmod(empty, 0o2755)
    return sub, empty


def test_inventory_records_directory_and_root_modes(tmp_path):
    _backup(tmp_path)
    inv = inventory(tmp_path)
    assert inv["directories"] == ["empty", "wal"]
    assert inv["directory_modes"] == {"empty": 0o2755, "wal": 0o750}
    assert inv["root_mode"] == stat.S_IMODE(tmp_path.stat().st_mode)


def test_subdirectory_made_world_writable_no_longer_verifies(tmp_path):
    sub, _ = _backup(tmp_path)
    write_manifest(tmp_path)
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"
    os.chmod(sub, 0o777)
    with pytest.raises(ValueError, match="modified_directories"):
        verify_manifest(tmp_path)
    os.chmod(sub, 0o750)
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"


def test_empty_directory_mode_change_is_caught(tmp_path):
    _, empty = _backup(tmp_path)
    write_manifest(tmp_path)
    os.chmod(empty, 0o755)  # setgid bit quietly stripped
    with pytest.raises(ValueError, match="modified_directories"):
        verify_manifest(tmp_path)


def test_root_made_world_writable_no_longer_verifies(tmp_path):
    _backup(tmp_path)
    write_manifest(tmp_path)
    original = stat.S_IMODE(tmp_path.stat().st_mode)
    os.chmod(tmp_path, 0o777)
    try:
        with pytest.raises(ValueError, match="root_mode"):
            verify_manifest(tmp_path)
    finally:
        os.chmod(tmp_path, original)
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"


def test_manifest_made_world_writable_no_longer_verifies(tmp_path):
    _backup(tmp_path)
    path = write_manifest(tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["manifest_mode"] == 0o600
    os.chmod(path, 0o666)
    with pytest.raises(ValueError, match="manifest_mode"):
        verify_manifest(tmp_path)
    os.chmod(path, 0o600)
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"


def test_legacy_manifest_without_mode_keys_still_verifies_hashes(tmp_path):
    sub, _ = _backup(tmp_path)
    path = write_manifest(tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    for key in ("directory_modes", "root_mode", "manifest_mode"):
        del saved[key]
    path.write_text(json.dumps(saved), encoding="utf-8")
    os.chmod(sub, 0o777)  # legacy manifest cannot attest this
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"


@pytest.mark.parametrize("mutate", [
    lambda s: s.update(directory_modes={"wal": 0o750}),            # missing a directory
    lambda s: s.update(directory_modes={"wal": 0o750, "empty": 0o2755, "ghost": 0o755}),
    lambda s: s["directory_modes"].update(wal=True),               # bool is not a mode
    lambda s: s["directory_modes"].update(wal="750"),
    lambda s: s["directory_modes"].update(wal=-1),
    lambda s: s["directory_modes"].update(wal=0o10000),
    lambda s: s.update(directory_modes=["wal", "empty"]),
    lambda s: s.update(root_mode="755"),
    lambda s: s.update(root_mode=False),
    lambda s: s.update(manifest_mode=0o10000),
])
def test_malformed_mode_keys_are_malformed_not_modified(tmp_path, mutate):
    _backup(tmp_path)
    path = write_manifest(tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    mutate(saved)
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="malformed") as exc:
        verify_manifest(tmp_path)
    assert "modified" not in str(exc.value)


def test_directory_modes_without_list_still_attest_set_and_modes(tmp_path):
    sub, _ = _backup(tmp_path)
    path = write_manifest(tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    del saved["directories"]
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"
    os.chmod(sub, 0o777)
    with pytest.raises(ValueError, match="modified_directories"):
        verify_manifest(tmp_path)
