"""Erasure rebuild/seal, fact grant cap, backup fold/mode hardening.

Probe 2026-12-16 (Страж): rebuild() admitted descendants of a refused
token carrier, the Trace seal comma-joined derived_from so splitting
"a,b" into ("a", "b") kept the seal, the tombstone phrase scan only
tried offsets within 32 excess chars, grant_recipient past the
audience cap returned True and left records() unreadable, backup
_fold_path ignored the central lookalike registries so slash/dot/
colon/dash twins coexisted, and a forged manifest_mode=0o666 with a
matching chmod verified as full attestation.
"""
import json
import os

import pytest

from core.backup_manifest import (MANIFEST_NAME, _fold_path, inventory,
                                  verify_manifest, write_manifest)
from core.erasure_recovery import TombstoneRegistry, Trace, erase_fact
from core.fact_store import FactStore


def test_rebuild_refuses_descendants_of_refused_carrier():
    registry = TombstoneRegistry()
    registry.erase("target1", distinctive_tokens=("бордо",))
    a = Trace("note-a", "text", "про бордо всё")
    b = Trace("note-b", "summary", "чистый", ("note-a",))
    c = Trace("note-c", "derived", "ещё чище", ("note-b",))
    clean = Trace("note-d", "text", "про чай")
    rebuilt = registry.rebuild([a, b, c, clean])
    assert [t.trace_id for t in rebuilt] == ["note-d"]
    # Order must not matter: descendants listed before the carrier
    # are the same recovery path.
    rebuilt = registry.rebuild([c, b, a, clean])
    assert [t.trace_id for t in rebuilt] == ["note-d"]


def test_trace_seal_distinguishes_comma_joined_derived_from():
    joined = Trace("n", "derived", "чистый", ("a,b",))
    split = Trace("n", "derived", "чистый", ("a", "b"))
    assert joined._seal != split._seal


def test_tampered_derived_from_split_does_not_open_tombstone():
    registry = TombstoneRegistry()
    registry.erase("target1", removed_ids=("a,b",))
    trace = Trace("n", "derived", "чистый", ("a,b",))
    assert registry.admit(trace) is False
    object.__setattr__(trace, "derived_from", ("a", "b"))
    with pytest.raises(ValueError):
        registry.admit(trace)


@pytest.mark.parametrize("left,right", [(20, 20), (40, 5), (5, 40),
                                        (100, 100)])
def test_tombstone_phrase_embedded_beyond_32_excess(left, right):
    registry = TombstoneRegistry()
    registry.erase("target1", distinctive_tokens=("клиника бордо",))
    text = "x" * left + "клиника бордо" + "y" * right
    assert registry.admit(Trace("n", "text", text)) is False
    # erase_fact already removed this trace; the tombstone must agree.
    report = erase_fact([Trace("target1", "text", "секрет"),
                         Trace("n", "text", text)], "target1",
                        distinctive_tokens=("клиника бордо",))
    assert report.remaining == ()


def test_tombstone_phrase_honest_long_words_still_admitted():
    registry = TombstoneRegistry()
    registry.erase("target1", distinctive_tokens=("клиника бордо",))
    text = "x" * 60 + "клиника чай" + "y" * 60
    assert registry.admit(Trace("n", "text", text)) is True


def test_grant_past_audience_cap_refused_and_store_readable(tmp_path):
    store = FactStore(str(tmp_path / "facts.db"))
    audience = tuple(f"r{i}" for i in range(1000))
    fid = store.write_fact("velan", "секрет", allowed_recipients=audience,
                           fact_id="F1")
    with pytest.raises(ValueError):
        store.grant_recipient("velan", fid, "r1000")
    records = store.records("velan")
    assert len(records) == 1
    assert records[0].allowed_recipients == audience
    # At the cap, re-granting an existing recipient and revoking
    # still work; after a revoke there is room again.
    assert store.grant_recipient("velan", fid, "r0") is True
    assert store.revoke_recipient("velan", fid, "r0") is True
    assert store.grant_recipient("velan", fid, "r1000") is True
    assert "r1000" in store.records("velan")[0].allowed_recipients
    store.close()


@pytest.mark.parametrize("honest,twin", [
    ("d/e.txt", "d\u2215e.txt"),        # division slash vs separator
    ("data.txt", "data\u00b7txt"),      # middle dot vs dot
    ("a.txt", "a.txt\ua789evil"),       # modifier colon: ADS stream
    ("a-b.txt", "a\u2010b.txt"),        # hyphen twin vs dash
])
def test_backup_lookalike_twins_collide(tmp_path, honest, twin):
    assert _fold_path(honest) == _fold_path(twin)
    for rel in (honest, twin):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="collide"):
        inventory(tmp_path)


def test_backup_honest_paths_still_inventory(tmp_path):
    (tmp_path / "d").mkdir()
    for rel in ("d/e.txt", "data.txt", "a-b.txt", "a_b.txt",
                "l\u00b7l.txt", "don\u2019t.txt"):
        (tmp_path / rel).write_bytes(b"fixture")
    write_manifest(tmp_path)
    result = verify_manifest(tmp_path)
    assert result["attestation_level"] == "full"
    assert result["warnings"] == []


def test_forged_manifest_mode_refused(tmp_path):
    (tmp_path / "db.dump").write_bytes(b"fixture")
    write_manifest(tmp_path)
    manifest = tmp_path / MANIFEST_NAME
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    assert saved["manifest_mode"] == 0o600
    saved["manifest_mode"] = 0o666
    manifest.write_text(json.dumps(saved), encoding="utf-8")
    os.chmod(manifest, 0o666)
    with pytest.raises(ValueError, match="manifest_mode"):
        verify_manifest(tmp_path)
