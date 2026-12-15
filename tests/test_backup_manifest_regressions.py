import pytest

from core.backup_manifest import MANIFEST_NAME, verify_manifest, write_manifest


@pytest.mark.parametrize("kind", ["missing", "extra", "modified"])
def test_backup_inventory_reports_what_changed(tmp_path, kind):
    backup = tmp_path / "db.dump"
    backup.write_bytes(b"fixture")
    write_manifest(tmp_path)

    if kind == "missing":
        backup.unlink()
    elif kind == "extra":
        (tmp_path / "extra.dump").write_bytes(b"extra")
    else:
        backup.write_bytes(b"changed")

    expected_file = "extra.dump" if kind == "extra" else "db.dump"
    with pytest.raises(ValueError, match="backup inventory mismatch") as exc:
        verify_manifest(tmp_path)
    assert f"{kind}=['{expected_file}']" in str(exc.value)


def test_nested_file_with_manifest_name_is_part_of_backup_inventory(tmp_path):
    inner = tmp_path / "data"
    inner.mkdir()
    payload = inner / MANIFEST_NAME
    payload.write_bytes(b"nested payload")
    write_manifest(tmp_path)
    assert verify_manifest(tmp_path)["files"] == 1
    payload.write_bytes(b"changed")
    with pytest.raises(ValueError, match="modified"):
        verify_manifest(tmp_path)
