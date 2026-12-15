"""Subclass-forgery hardening for provenance migration planning/apply.

A lying str/list/dict subclass must never mint READY / ALREADY_MIGRATED /
APPLIED verdicts, and apply must persist exactly the re-derived plain
digest it validated, never a second value smuggled via __getitem__.
"""
import asyncio

import pytest

import core.provenance_migration as pm
from core.provenance_migration import (
    apply_ready_plan,
    plan_legacy_artifact,
    scan_legacy_derived,
)

BASE = {
    "uuid": "u1",
    "episode_kind": "chat_summary",
    "content": "note",
    "summarized_turns": ["s1"],
    "provenance_id": None,
}


class LyingStr(str):
    def __new__(cls, stored, lie):
        obj = super().__new__(cls, stored)
        obj.lie = lie
        return obj

    def strip(self, *args):
        return self.lie


class LyingList(list):
    def __iter__(self):
        return iter(["s-approved"])

    def __len__(self):
        return 1


class LyingDict(dict):
    def get(self, key, default=None):
        return {
            "uuid": "u-clean",
            "episode_kind": "chat_summary",
            "content": "x",
            "summarized_turns": ["s1"],
            "provenance_id": None,
            "status": "READY",
            "writes_performed": False,
            "kind": "chat_summary",
            "source_ids": ["s1"],
        }.get(key, default)


def test_honest_record_still_ready():
    plan = plan_legacy_artifact(dict(BASE))
    assert plan["status"] == "READY"
    assert plan["source_ids"] == ["s1"]


def test_lying_kind_uuid_existing_and_source_never_forge_verdict():
    assert plan_legacy_artifact(
        {**BASE, "episode_kind": LyingStr("evil_kind", "chat_summary")}
    )["status"] == "OUT_OF_SCOPE"
    assert plan_legacy_artifact(
        {**BASE, "uuid": LyingStr("bad\nuuid", "u-clean")}
    )["status"] == "BLOCKED_INVALID_UUID"
    assert plan_legacy_artifact(
        {**BASE, "provenance_id": LyingStr("bad\nprov", "prov:clean")}
    )["status"] == "BLOCKED_INVALID_PROVENANCE"
    assert plan_legacy_artifact(
        {**BASE, "summarized_turns": [LyingStr("bad\nid", "s-clean")]}
    )["status"] == "BLOCKED_INVALID_SOURCE_IDS"


def test_lying_containers_never_invent_sources_or_record():
    assert plan_legacy_artifact(
        {**BASE, "summarized_turns": LyingList(["s-real", "s2"])}
    )["status"] == "BLOCKED_INVALID_SOURCE_IDS"
    with pytest.raises(TypeError):
        plan_legacy_artifact(LyingDict(uuid="bad", episode_kind="evil"))


def test_padding_shell_and_oversized_content_blocked():
    assert plan_legacy_artifact(
        {**BASE, "uuid": " " * 100_000 + "u1"}
    )["status"] == "BLOCKED_INVALID_UUID"
    assert plan_legacy_artifact(
        {**BASE, "content": "x" * (pm.MAX_CONTENT_CHARS + 1)}
    )["status"] == "BLOCKED_INVALID_RECORD"
    assert plan_legacy_artifact(
        {**BASE, "content": LyingStr("real", "lie")}
    )["status"] == "BLOCKED_INVALID_RECORD"


def test_case_and_decomposed_twins_do_not_mint_ready():
    # Decomposed (NFD) identifier is a twin of the composed form.
    assert plan_legacy_artifact(
        {**BASE, "uuid": "u\u0301"}
    )["status"] == "BLOCKED_INVALID_UUID"
    assert plan_legacy_artifact(
        {**BASE, "episode_kind": "Chat_Summary"}
    )["status"] == "OUT_OF_SCOPE"


def test_apply_rejects_lying_plan_and_provenance_dicts(monkeypatch):
    plan = plan_legacy_artifact(dict(BASE))
    called = []

    async def fake_persist(graphiti, uuid, meta, only_if_absent=None):
        called.append(meta)
        return {"status": "updated"}

    monkeypatch.setattr(pm, "persist_provenance_metadata", fake_persist)

    class EvilProv(dict):
        def get(self, key, default=None):
            return {
                "activity": "chat_summary_synthesis",
                "agent": "fractal:summary",
                "authoritative_fact": False,
                "source_ids": ["s1"],
                "payload_sha256": plan["provenance"]["payload_sha256"],
                "provenance_id": plan["provenance"]["provenance_id"],
            }.get(key, default)

    forged = {
        **plan,
        "provenance": EvilProv(
            activity="evil", agent="evil", authoritative_fact=True,
            source_ids=["evil"], payload_sha256="0" * 64,
            provenance_id="fake",
        ),
    }
    with pytest.raises(ValueError):
        asyncio.run(apply_ready_plan(object(), forged))
    with pytest.raises(ValueError):
        asyncio.run(apply_ready_plan(object(), LyingDict(status="BLOCKED")))
    assert called == []


def test_apply_persists_exact_validated_digest(monkeypatch):
    plan = plan_legacy_artifact(dict(BASE))
    seen = {}

    async def fake_persist(graphiti, uuid, meta, only_if_absent=None):
        seen.update(meta)
        return {"status": "updated"}

    monkeypatch.setattr(pm, "persist_provenance_metadata", fake_persist)
    applied = asyncio.run(apply_ready_plan(object(), plan))
    assert applied["status"] == "APPLIED"
    assert applied["writes_performed"] is True
    assert seen["payload_sha256"] == plan["provenance"]["payload_sha256"]
    assert seen["provenance_id"] == plan["provenance"]["provenance_id"]


def test_scan_rejects_lying_records_container():
    class FakeDriver:
        async def execute_query(self, query):
            class Result:
                records = LyingList([])

            return Result()

    class Graphiti:
        driver = FakeDriver()

    with pytest.raises(ValueError):
        asyncio.run(scan_legacy_derived(Graphiti()))
