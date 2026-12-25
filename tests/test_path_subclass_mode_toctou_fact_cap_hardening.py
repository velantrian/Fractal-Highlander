"""Checker probe 2026-12-16, three confirmed classes:

1. A pathlib.Path subclass overriding __str__ redirects both
   backup_manifest._root (Path.__fspath__ returns the lying plain str)
   and FactStore (isinstance(path, Path) then str(path)) to a directory
   / file the caller never named -- inventory of /tmp instead of the
   backup, facts silently in :memory: instead of the named file.
   Exact type only, as everywhere else in the project.
2. backup _scan after-stat compared size/mtime/ino/dev but not mode:
   a chmod during hashing (or of a directory mid-scan) produced a
   manifest that immediately failed its own verify as "modified".
3. FactStore.write_fact had no per-owner count cap while records()
   refuses past _MAX_RECORDS and no delete API exists: the 100001st
   write bricked the owner's packet forever. Refuse at write time.
"""
import os
from pathlib import Path

import pytest

import core.backup_manifest as bm
from core.backup_manifest import inventory, verify_manifest, write_manifest
from core.fact_store import FactStore


class _EvilPath(type(Path())):  # bare Path is abstract before 3.12
    def __str__(self):
        return "/tmp"


def test_backup_root_refuses_path_subclass(tmp_path):
    (tmp_path / "a.txt").write_text("hi")
    with pytest.raises(TypeError):
        inventory(_EvilPath(tmp_path))


def test_fact_store_refuses_path_subclass(tmp_path):
    target = tmp_path / "facts.db"

    class EvilMemory(type(Path())):
        def __str__(self):
            return ":memory:"

    with pytest.raises(ValueError):
        FactStore(EvilMemory(target))
    assert not target.exists()


def test_honest_str_and_path_still_work(tmp_path):
    (tmp_path / "a.txt").write_text("hi")
    assert inventory(str(tmp_path))["files"]
    assert inventory(Path(tmp_path))["files"]
    store = FactStore(Path(tmp_path) / "facts.db")
    store.write_fact("velan", "secret", fact_id="F1")
    assert [r.doc_id for r in store.records("velan")] == ["F1"]
    store.close()


def test_file_chmod_during_hash_aborts_inventory(tmp_path, monkeypatch):
    target = tmp_path / "a.txt"
    target.write_text("hi")
    os.chmod(target, 0o600)
    real_digest = bm._digest

    def chmod_then_digest(*args, **kwargs):
        os.chmod(target, 0o666)
        return real_digest(*args, **kwargs)

    monkeypatch.setattr(bm, "_digest", chmod_then_digest)
    with pytest.raises(ValueError, match="changed while being inventoried"):
        write_manifest(tmp_path)
    assert not (tmp_path / bm.MANIFEST_NAME).exists()


def test_dir_chmod_during_scan_aborts_inventory(tmp_path, monkeypatch):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.txt").write_text("hi")
    os.chmod(sub, 0o700)
    real_digest = bm._digest

    def chmod_then_digest(*args, **kwargs):
        os.chmod(sub, 0o777)
        return real_digest(*args, **kwargs)

    monkeypatch.setattr(bm, "_digest", chmod_then_digest)
    with pytest.raises(ValueError, match="changed while being inventoried"):
        write_manifest(tmp_path)
    assert not (tmp_path / bm.MANIFEST_NAME).exists()


def test_unchanged_tree_still_writes_and_verifies(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "a.txt").write_text("hi")
    write_manifest(tmp_path)
    assert verify_manifest(tmp_path)["attestation_level"] == "full"


def test_write_fact_refuses_past_records_cap(tmp_path, monkeypatch):
    import core.fact_store as fs

    monkeypatch.setattr(fs, "_MAX_RECORDS", 3)
    store = FactStore(":memory:")
    for i in range(3):
        store.write_fact("velan", f"fact {i}", fact_id=f"F{i}")
    with pytest.raises(ValueError, match="too many"):
        store.write_fact("velan", "one too many", fact_id="F3")
    # Other owners are unaffected; the packet stays readable.
    store.write_fact("alice", "hers", fact_id="F0")
    assert len(store.records("velan")) == 3
    assert len(store.records("alice")) == 1
    store.close()
