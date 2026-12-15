"""Homoglyph/look-alike identity and migration claim honesty.

Probed 2026-12-15 (DeepSeek coordinator, Luna cases, Nemotron order):
plan_consolidation promoted every padded/zwsp/bidi/homoglyph variant of
one uuid separately; provenance labels accepted bidi/zwsp and homoglyph
source ids; Migration statements stayed mutable after validation, an
empty claim still ran statements, and a no-match applied-flip still
reported "applied".
"""
import asyncio
from types import SimpleNamespace

import pytest

from core.memory_lifecycle import plan_consolidation
from core.migrations import Migration, apply_migrations
from core.provenance_persistence import _normalized_metadata, persist_provenance_metadata

STRONG = {k: 1.0 for k in (
    "relevance", "frequency", "query_diversity", "recency",
    "consolidation", "conceptual_richness")}


def _cand(uuid):
    return {"uuid": uuid, "signals": dict(STRONG), "origin_class": "owner",
            "recall_count": 5, "unique_queries": 5}


def test_lookalike_uuid_variants_never_promote():
    plan = plan_consolidation([
        _cand("abc"), _cand("аbc"), _cand(" abc "), _cand("a\u200bbc"),
        _cand("abc\u202e"), _cand("a bc"), _cand("абв"),
    ])
    decisions = [c["explanation"]["decision"] for c in plan["candidates"]]
    # " abc " canonicalizes to the already-seen "abc" (duplicate, kept
    # episodic); homoglyph/zwsp/bidi/inner-space are not identities;
    # pure Cyrillic stays valid.
    assert decisions == [
        "PROMOTE_CANDIDATE", "KEEP_EPISODIC", "KEEP_EPISODIC",
        "KEEP_EPISODIC", "KEEP_EPISODIC", "KEEP_EPISODIC",
        "PROMOTE_CANDIDATE",
    ]


def test_oversized_uuid_not_echoed_into_plan():
    plan = plan_consolidation([_cand("x" * 100_000)])
    cand = plan["candidates"][0]
    assert cand["uuid"] is None
    assert cand["explanation"]["decision"] == "KEEP_EPISODIC"


def test_provenance_labels_reject_bidi_zwsp_surrogate():
    for meta in (
        {"provenance_agent": "agent\u202egnp"},
        {"provenance_activity": "mig\u200bration"},
        {"provenance_id": "p\ud8001"},
        {"derived_source_ids": ["abc", "аbc"]},
        {"derived_source_ids": ["a b"]},
        {"provenance_id": "аbc"},
    ):
        with pytest.raises(ValueError):
            _normalized_metadata(meta)


def test_provenance_free_labels_may_mix_scripts():
    md = _normalized_metadata({
        "provenance_agent": "Велантриец agent",
        "provenance_activity": "миграция provenance",
        "derived_source_ids": ["t1", " t1 ", "t2"],
    })
    assert md["derived_source_ids"] == ["t1", "t2"]
    assert md["authoritative_fact"] is False


def test_provenance_episode_uuid_must_be_canonical():
    graphiti = SimpleNamespace(driver=SimpleNamespace())
    with pytest.raises(ValueError):
        asyncio.run(persist_provenance_metadata(
            graphiti, "аbc", {"provenance_id": "p1"}))


def test_migration_statements_immutable_after_validation():
    mig = Migration("001.cypher", "abc", ["CREATE (n)"])
    assert mig.statements == ("CREATE (n)",)
    with pytest.raises(AttributeError):
        mig.statements.append("CREATE (m)")


def test_migration_id_and_checksum_reject_lookalikes():
    for bad in ("001_а.cypher", "001_a\u202e.cypher", "001_a\u200b.cypher",
                "001 a.cypher"):
        with pytest.raises(ValueError):
            Migration(bad, "abc", ["CREATE (n)"])
    with pytest.raises(ValueError):
        Migration("001.cypher", " abc ", ["CREATE (n)"])


class _Driver:
    def __init__(self, ledger=None, claim_records="own", flip_records="own"):
        self.ledger = ledger or {}
        self.claim_records = claim_records
        self.flip_records = flip_records
        self.executed = []

    async def execute_query(self, query, **kw):
        self.executed.append(query)
        if "RETURN m.migration_id AS id" in query and "MATCH (m:Migration) RETURN" in query:
            return SimpleNamespace(records=[
                {"id": k, "checksum": v.get("checksum"),
                 "status": v.get("status"), "applied_at": None}
                for k, v in self.ledger.items()])
        if "MERGE (m:Migration" in query:
            if self.claim_records == "own":
                return SimpleNamespace(records=[{
                    "status": "applying", "claim_token": kw["token"],
                    "checksum": kw["checksum"]}])
            return SimpleNamespace(records=self.claim_records)
        if "SET m.status = 'applied'" in query:
            if self.flip_records == "own":
                return SimpleNamespace(records=[{"id": kw["id"]}])
            return SimpleNamespace(records=self.flip_records)
        return SimpleNamespace(records=[])


def _g(driver):
    return SimpleNamespace(driver=driver)


def test_empty_claim_never_runs_statements():
    d = _Driver(claim_records=[])
    with pytest.raises(RuntimeError, match="claim returned no ledger row"):
        asyncio.run(apply_migrations(_g(d), migrations=[
            Migration("001.cypher", "a", ["CREATE (n)"])]))
    assert "CREATE (n)" not in d.executed


def test_no_match_flip_is_partial_unknown_not_applied():
    d = _Driver(flip_records=[])
    with pytest.raises(RuntimeError, match="partial-unknown"):
        asyncio.run(apply_migrations(_g(d), migrations=[
            Migration("001.cypher", "a", ["CREATE (n)"])]))
    assert "CREATE (n)" in d.executed


def test_dirty_ledger_id_refused_instead_of_rerun():
    for dirty in (" 001.cypher ", "001_а.cypher", "001\u200b.cypher"):
        d = _Driver({dirty: {"checksum": "a", "status": "applied"}})
        with pytest.raises(RuntimeError, match="malformed migration ledger"):
            asyncio.run(apply_migrations(_g(d), migrations=[
                Migration("001.cypher", "a", ["CREATE (n)"])]))
        assert "CREATE (n)" not in d.executed


def test_explicit_migration_list_capped():
    migs = [Migration(f"{i:05d}.cypher", "s", ["CREATE (n)"])
            for i in range(1001)]
    with pytest.raises(ValueError, match="too many migrations"):
        asyncio.run(apply_migrations(_g(_Driver()), migrations=migs))
