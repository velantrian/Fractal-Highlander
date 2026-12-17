"""write_manifest must never produce a manifest verify_manifest rejects.

Probe 2026-12-16: a tree whose relative paths exceed MAX_PATH_CHARS
(30 directories of ~184 chars, file path 5555 chars) was inventoried
and written happily, then verify_manifest refused its own manifest as
"malformed backup manifest directories" -- the backup looked written
but could never verify. The scan's claim() now enforces the same
recordable-path predicate verify applies, so the refusal happens at
inventory/write time, before any manifest exists.
"""
import os

import pytest

from core.backup_manifest import (MANIFEST_NAME, MAX_PATH_CHARS, inventory,
                                  verify_manifest, write_manifest)


def _make_tree(root, target_rel_len):
    """Create nested dirs + f.txt so the file's relative path is exactly
    target_rel_len chars, stepping by descriptor (PATH_MAX-safe)."""
    suffix = "/f.txt"
    dirs_len = target_rel_len - len(suffix)
    names = []
    remaining = dirs_len
    while remaining > 0:
        # component plus its separating slash, last one without slash
        take = min(200, remaining)
        if remaining - take == 1:  # would leave a 1-char tail after slash
            take -= 1
        names.append("d" * take)
        remaining -= take + (1 if remaining > take else 0)
    assert len("/".join(names) + suffix) == target_rel_len
    fd = os.open(root, os.O_RDONLY)
    try:
        for name in names:
            os.mkdir(name, dir_fd=fd)
            next_fd = os.open(name, os.O_RDONLY, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        file_fd = os.open("f.txt", os.O_WRONLY | os.O_CREAT, 0o600, dir_fd=fd)
        try:
            os.write(file_fd, b"hi")
        finally:
            os.close(file_fd)
    finally:
        os.close(fd)


def _remove_tree(root):
    # Descriptor-stepping removal: shutil.rmtree by path hits PATH_MAX.
    stack = [(os.open(root, os.O_RDONLY), None, None)]
    order = []
    while stack:
        fd, parent_fd, name = stack.pop()
        order.append((fd, parent_fd, name))
        for entry in os.listdir(fd):
            info = os.stat(entry, dir_fd=fd, follow_symlinks=False)
            if os.path.isdir(os.path.join("/proc/self/fd", str(fd), entry)) \
                    and not os.path.islink(
                        os.path.join("/proc/self/fd", str(fd), entry)):
                stack.append((os.open(entry, os.O_RDONLY, dir_fd=fd), fd, entry))
            else:
                os.unlink(entry, dir_fd=fd)
    for fd, parent_fd, name in reversed(order):
        os.close(fd)
        if parent_fd is not None:
            os.rmdir(name, dir_fd=parent_fd)


@pytest.fixture()
def long_root(tmp_path):
    root = tmp_path / "backup"
    root.mkdir()
    yield root
    _remove_tree(root)
    root.rmdir()


def test_path_over_cap_refused_at_write_no_manifest_left(long_root):
    _make_tree(long_root, MAX_PATH_CHARS + 500)
    with pytest.raises(ValueError, match="too long|too deep"):
        write_manifest(long_root)
    assert not (long_root / MANIFEST_NAME).exists()


def test_path_over_cap_refused_at_inventory(long_root):
    _make_tree(long_root, MAX_PATH_CHARS + 1)
    with pytest.raises(ValueError, match="too long|too deep"):
        inventory(long_root)


def test_path_exactly_at_cap_writes_and_verifies(long_root):
    _make_tree(long_root, MAX_PATH_CHARS)
    write_manifest(long_root)
    result = verify_manifest(long_root)
    assert result["attestation_level"] == "full"
