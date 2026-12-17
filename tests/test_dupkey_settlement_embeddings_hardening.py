"""Duplicate-JSON-key residual: settlement proof + embedding cache.

Probe 2026-12-17 (hidden_files/highlander-dupkey-residual-probe-2026-12-17-0220.py,
HOLES=6/11 twice identical): observer_stage_log already refused dup keys,
but explain_settlement parsed stored link_proof last-wins -- a forged first
"uuid"/"content_sha256" pair plus an honest second pair attested
basis_verified=True while a first-wins auditor reads the forgery; NaN/
Infinity constants (not JSON) also verified. EmbeddingCache._load_from_disk
likewise loaded the second of duplicate top-level/"embedding" keys.
fact_store._stored_people was already clean (list-of-str type gate).
"""
import hashlib
import json

import pytest

from core.embeddings import EmbeddingCache
from core.settlement import decision_hash, explain_settlement

SHA = hashlib.sha256(b"hi").hexdigest()
HONEST = (f'"uuid": "u1", "basis": "content_fingerprint_after_attempt", '
          f'"content_sha256": "{SHA}", "attempt_proof_key": "{SHA}"')


class _Res:
    def __init__(self, records):
        self.records = records


class _G:
    def __init__(self, audit, att):
        self.driver = type("D", (), {
            "execute_query": lambda s, q, **kw: self._run(q, kw)})()
        self._audit, self._att = audit, att

    async def _run(self, q, kw):
        if "properties" in q:
            return _Res([{"a": self._audit}])
        if "Episodic {uuid" in q:
            return _Res([{"g": "g", "c": "hi"}])
        if "Episodic {group_id" in q:
            return _Res([])
        if "FractalChatWriteAttempt" in q:
            return _Res([self._att])
        return _Res([])


def _world(link_proof):
    dh = decision_hash("chat", "k", "g", "contained", "alice", None, None, ["u1"])
    audit = {"audit_id": "a1", "kind": "chat", "attempt_key": "k", "group_id": "g",
             "outcome": "contained", "status": "COMMITTED", "decided_by": "alice",
             "basis_kind": None, "evidence_ref": None, "episode_uuids": ["u1"],
             "decision_hash": dh, "link_proof": link_proof}
    att = {"group_id": "g", "state": "SETTLED", "proof_key": SHA, "recorded": None,
           "since": "2026-01-01T00:00:00", "attempted": True, "settled": True,
           "audit": "a1", "dh": dh, "rev": 0, "old_enough": True}
    return _G(audit, att)


@pytest.mark.asyncio
async def test_clean_proof_still_verifies():
    out = await explain_settlement(_world("[{" + HONEST + "}]"),
                                   kind="chat", key="k")
    assert out["basis_verified"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("proof", [
    '[{"uuid": "evil", "basis": "recorded_uuid", ' + HONEST + "}]",
    '[{"content_sha256": "' + "0" * 64 + '", ' + HONEST + "}]",
    '[{"attempt_proof_key": "forged", ' + HONEST + "}]",
    "[{" + HONEST + ', "extra": NaN}]',
    "[{" + HONEST + ', "extra": Infinity}]',
    "[{" + HONEST + ', "extra": -Infinity}]',
])
async def test_ambiguous_proof_never_verifies(proof):
    out = await explain_settlement(_world(proof), kind="chat", key="k")
    assert out["basis_verified"] is False
    assert {"link_proof_corrupt": True} in out["audits"][0]["checks"]


def _cache(tmp_path, text):
    p = tmp_path / "cache.json"
    p.write_text(text, encoding="utf-8")
    return EmbeddingCache(cache_file=p, max_size=10)


def test_clean_cache_still_loads(tmp_path):
    cache = _cache(tmp_path, '{"m:k": [0.1, 0.2]}')
    retained, _ = cache._load_from_disk()
    assert [e.embedding for e in retained.values()] == [[0.1, 0.2]]


@pytest.mark.parametrize("text", [
    '{"m:k": [9.0, 9.0], "m:k": [0.1, 0.2]}',
    '{"m:k": {"embedding": [9.0, 9.0], "embedding": [0.1, 0.2],'
    ' "created_at": "2026-12-16T00:00:00+00:00"}}',
])
def test_ambiguous_cache_refused(tmp_path, text):
    cache = _cache(tmp_path, text)
    with pytest.raises(ValueError):
        cache._load_from_disk()


def test_nan_entry_skipped_honest_neighbour_survives(tmp_path):
    # Pre-existing per-entry contract, kept: NaN/Infinity vectors are
    # skipped by vector validation, the whole file is not refused.
    cache = _cache(tmp_path, '{"m:bad": [NaN, 0.2], "m:good": [0.5]}')
    retained, _ = cache._load_from_disk()
    assert [e.embedding for e in retained.values()] == [[0.5]]


@pytest.mark.asyncio
async def test_ambiguous_cache_fails_closed_to_empty(tmp_path):
    cache = _cache(tmp_path, '{"m:k": [9.0, 9.0], "m:k": [0.1, 0.2]}')
    await cache._ensure_loaded()
    assert cache._cache == {}
