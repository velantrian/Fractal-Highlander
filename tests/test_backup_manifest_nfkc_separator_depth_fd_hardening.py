"""Backup-manifest separator twins, deep paths, wide trees (probe 2026-12-16).

_fold_path split on ASCII backslash before NFKC, so a fullwidth
backslash (U+FF3C) became a separator only after splitting and its
twin pair inventoried as distinct files. verify_manifest built every
path prefix by join (quadratic on a deep manifest path, no depth
cap), and _scan held an open FD per sibling directory, so a wide
legitimate tree died with a misleading "directory changed".
"""
import hashlib
import json
import os

import pytest

from core.backup_manifest import MANIFEST_NAME, _fold_path, inventory, verify_manifest


def test_fullwidth_backslash_twins_separator():
    assert _fold_path("d＼e.txt") == _fold_path("d/e.txt")
    assert _fold_path("d﹨e.txt") == _fold_path("d/e.txt")
    assert _fold_path("d／e.txt") == _fold_path("d/e.txt")


def test_inventory_refuses_fullwidth_backslash_twin(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "e.txt").write_bytes(b"real")
    (tmp_path / "d＼e.txt").write_bytes(b"twin")
    with pytest.raises(ValueError):
        inventory(tmp_path)


def test_verify_deep_manifest_path_refused_fast(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"x")
    path = "/".join(["a"] * 5000) + "/f.txt"
    manifest = {"format": "fractal-backup-inventory-v1",
                "database_consistency": "NOT_VERIFIED",
                "restore": "NOT_VERIFIED", "directories": [],
                "files": [{"path": path, "bytes": 1,
                           "sha256": hashlib.sha256(b"x").hexdigest()}]}
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        verify_manifest(tmp_path)


def test_wide_tree_inventories(tmp_path):
    (tmp_path / "a.txt").write_bytes(b"x")
    for i in range(300):
        (tmp_path / f"d{i:04d}").mkdir()
        (tmp_path / f"d{i:04d}" / "f.txt").write_bytes(b"y")
    result = inventory(tmp_path)
    assert len(result["directories"]) == 300
    assert len(result["files"]) == 301


def test_wide_tree_fd_bounded(tmp_path, monkeypatch):
    # Count simultaneously open directory FDs via os.open wrapper:
    # width must not translate into open descriptors.
    (tmp_path / "a.txt").write_bytes(b"x")
    for i in range(120):
        (tmp_path / f"d{i:04d}").mkdir()
    real_open = os.open
    live = {"now": 0, "peak": 0}

    def counting_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if flags & getattr(os, "O_DIRECTORY", 0):
            live["now"] += 1
            live["peak"] = max(live["peak"], live["now"])
            orig_close = os.close

            def close_once(f, _orig=orig_close):
                if f == fd:
                    live["now"] -= 1
                return _orig(f)
            monkeypatch.setattr(os, "close", close_once)
        return fd

    monkeypatch.setattr(os, "open", counting_open)
    inventory(tmp_path)
    assert live["peak"] <= 4
