import json
import os

import pytest

import core.backup_manifest as bm
from core.backup_manifest import MANIFEST_NAME, inventory, verify_manifest, write_manifest


def _manifest(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    write_manifest(tmp_path)
    path = tmp_path / MANIFEST_NAME
    return path, json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("bad", ["", "   ", "\n\t"])
def test_empty_backup_directory_is_not_the_current_directory(bad, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    with pytest.raises(ValueError, match="must not be empty"):
        inventory(bad)
    with pytest.raises(ValueError, match="must not be empty"):
        write_manifest(bad)
    assert not (tmp_path / MANIFEST_NAME).exists()


def test_duplicate_json_keys_do_not_verify(tmp_path):
    path, saved = _manifest(tmp_path)
    raw = ('{"format":"fractal-backup-inventory-v1",'
           '"database_consistency":"NOT_VERIFIED","restore":"NOT_VERIFIED",'
           '"files":[],"files":' + json.dumps(saved["files"]) + ',"directories":[]}')
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate keys"):
        verify_manifest(tmp_path)
    # Duplicate key inside a file entry is refused too.
    entry = saved["files"][0]
    raw_entry = ('{"path":"db.dump","path":"db.dump","bytes":%d,"sha256":"%s"}'
                 % (entry["bytes"], entry["sha256"]))
    saved_raw = json.dumps({k: v for k, v in saved.items() if k != "files"})
    path.write_text(saved_raw[:-1] + ',"files":[' + raw_entry + "]}", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate keys"):
        verify_manifest(tmp_path)


def test_unknown_top_level_key_is_malformed_not_ignored(tmp_path):
    path, saved = _manifest(tmp_path)
    saved["verified"] = True
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown top-level"):
        verify_manifest(tmp_path)


def test_malformed_entry_is_not_reported_as_modified_file(tmp_path):
    path, saved = _manifest(tmp_path)
    for mutate in (
        lambda e: e.update(bytes=str(e["bytes"])),
        lambda e: e.update(bytes=True),
        lambda e: e.update(sha256=e["sha256"].upper()),
        lambda e: e.update(extra="field"),
        lambda e: e.update(path="../db.dump"),
        lambda e: e.update(path=MANIFEST_NAME),
    ):
        broken = json.loads(json.dumps(saved))
        mutate(broken["files"][0])
        path.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(ValueError, match="malformed|invalid") as exc:
            verify_manifest(tmp_path)
        assert "modified" not in str(exc.value)


def test_directory_order_is_not_a_mismatch_but_bad_entries_are_malformed(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    (tmp_path / "aaa").mkdir()
    (tmp_path / "sub").mkdir()
    write_manifest(tmp_path)
    path = tmp_path / MANIFEST_NAME
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["directories"] = list(reversed(saved["directories"]))
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert verify_manifest(tmp_path)["status"] == "HASHES_VERIFIED"
    for bad_dirs in ([""], [".."], ["/etc"], ["sub/"], ["a//b"], ["sub", "sub"]):
        saved["directories"] = bad_dirs
        path.write_text(json.dumps(saved), encoding="utf-8")
        with pytest.raises(ValueError, match="malformed backup manifest directories"):
            verify_manifest(tmp_path)


def test_non_utf8_filename_refused_by_name_not_raw_crash(tmp_path):
    fd = os.open(os.path.join(os.fsencode(tmp_path), b"bad-\xff.txt"),
                 os.O_CREAT | os.O_WRONLY)
    os.write(fd, b"x")
    os.close(fd)
    with pytest.raises(ValueError, match="not valid UTF-8"):
        inventory(tmp_path)
    with pytest.raises(ValueError, match="not valid UTF-8"):
        write_manifest(tmp_path)
    assert not (tmp_path / MANIFEST_NAME).exists()


def test_newline_filename_cannot_forge_log_lines(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    os.symlink("/etc/passwd", tmp_path / "evil\nFAKE LOG LINE")
    with pytest.raises(ValueError) as exc:
        inventory(tmp_path)
    assert "\nFAKE" not in str(exc.value)
    assert "\\nFAKE" in str(exc.value)


def test_symlink_and_fifo_manifest_rejected_without_hanging(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    os.symlink("/etc/passwd", tmp_path / MANIFEST_NAME)
    with pytest.raises(ValueError, match="not a regular file"):
        verify_manifest(tmp_path)
    (tmp_path / MANIFEST_NAME).unlink()
    os.mkfifo(tmp_path / MANIFEST_NAME)
    with pytest.raises(ValueError, match="not a regular file"):
        verify_manifest(tmp_path)


def test_write_never_produces_unverifiable_oversize_manifest(tmp_path, monkeypatch):
    (tmp_path / "db.dump").write_bytes(b"snapshot")
    monkeypatch.setattr(bm, "MAX_MANIFEST_BYTES", 10)
    with pytest.raises(ValueError, match="would exceed size limit"):
        write_manifest(tmp_path)
    assert not (tmp_path / MANIFEST_NAME).exists()
