"""FactStore open: no fd leak on refusal, no world-readable window.

Probed 2026-12-16: the sidecar-symlink / chmod refusal ran *after*
sqlite3.connect, outside the try that closes the connection, so every
refused open leaked one fd (20 refusals -> +20 fds) -- a retry loop
against a tampered store exhausts the process. And an existing
world-readable store was chmodded only after connect + schema
attestation/migration, so secret facts sat readable through the whole
open; a brand-new store was created by sqlite under the process umask
(0644 at umask 0) and tightened afterwards.
"""
import os
import stat

import pytest

from core.fact_store import FactStore


def _fd_count():
    return len(os.listdir("/proc/self/fd"))


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"),
                    reason="fd accounting needs /proc")
def test_refused_open_does_not_leak_fds(tmp_path):
    db = tmp_path / "facts.db"
    FactStore(db).close()
    (tmp_path / "facts.db-wal").symlink_to("/etc/hostname")
    before = _fd_count()
    for _ in range(20):
        with pytest.raises(ValueError):
            FactStore(db)
    assert _fd_count() <= before


def test_existing_store_tightened_before_migration(tmp_path, monkeypatch):
    # A legacy-schema store is migrated (facts copied) during open; the
    # file must already be owner-only before sqlite touches it, not
    # chmodded after the copy. Observe the mode at connect time.
    import sqlite3

    db = tmp_path / "facts.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE facts (\n"
        "    fact_id TEXT PRIMARY KEY,\n"
        "    owner_id TEXT NOT NULL,\n"
        "    text TEXT NOT NULL,\n"
        "    allowed_recipients TEXT NOT NULL DEFAULT '[]',\n"
        "    observed_by TEXT NOT NULL DEFAULT '[]'\n"
        ")")
    conn.execute("INSERT INTO facts VALUES "
                 "('F-1','velan','secret','[]','[]')")
    conn.commit(); conn.close()
    os.chmod(db, 0o644)

    seen = {}
    real_connect = sqlite3.connect

    def spy(path, *a, **kw):
        seen["mode"] = stat.S_IMODE(os.stat(path).st_mode)
        return real_connect(path, *a, **kw)

    monkeypatch.setattr("core.fact_store.sqlite3.connect", spy)
    store = FactStore(db)
    try:
        assert seen["mode"] == 0o600
        assert store.records("velan")[0].source.text == "secret"
    finally:
        store.close()


def test_new_store_created_owner_only_under_permissive_umask(tmp_path,
                                                             monkeypatch):
    import sqlite3

    db = tmp_path / "facts.db"
    seen = {}
    real_connect = sqlite3.connect

    def spy(path, *a, **kw):
        seen["mode"] = (stat.S_IMODE(os.stat(path).st_mode)
                        if os.path.exists(path) else None)
        return real_connect(path, *a, **kw)

    monkeypatch.setattr("core.fact_store.sqlite3.connect", spy)
    old = os.umask(0)
    try:
        store = FactStore(db)
    finally:
        os.umask(old)
    try:
        # Pre-created owner-only: sqlite never creates it 0644.
        assert seen["mode"] == 0o600
        assert stat.S_IMODE(os.stat(db).st_mode) == 0o600
        store.write_fact("velan", "secret fact", fact_id="F-1")
        assert store.records("velan")[0].source.text == "secret fact"
    finally:
        store.close()


def test_sidecar_symlink_refused_before_connect(tmp_path, monkeypatch):
    import sqlite3

    db = tmp_path / "facts.db"
    FactStore(db).close()
    (tmp_path / "facts.db-journal").symlink_to("/etc/hostname")

    def boom(*a, **kw):
        raise AssertionError("connect must not run for a refused store")

    monkeypatch.setattr("core.fact_store.sqlite3.connect", boom)
    with pytest.raises(ValueError):
        FactStore(db)


def test_honest_open_still_works(tmp_path):
    db = tmp_path / "facts.db"
    store = FactStore(db)
    store.write_fact("velan", "жена знает", allowed_recipients=["wife"],
                     fact_id="F-1")
    store.close()
    again = FactStore(db)
    try:
        assert again.records("velan")[0].allowed_recipients == ("wife",)
    finally:
        again.close()
    mem = FactStore(":memory:")
    mem.write_fact("velan", "in memory", fact_id="F-1")
    assert mem.records("velan")[0].source.text == "in memory"
    mem.close()
