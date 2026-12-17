"""Self-source lineage in provenance migration.

A legacy derived episode that lists its own uuid among its sources is a
self-loop, not lineage: it used to plan READY and apply stamped provenance
attesting the episode derived from itself (derived_graph already refuses
self-derivation). Padding must not disguise the loop, and a hand-assembled
READY plan must fail at apply before any write.
"""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from core.provenance import build_provenance_record
from core.provenance_migration import (
    apply_ready_plan,
    plan_legacy_artifact,
    scan_legacy_derived,
)

BASE = {
    "uuid": "ep-1",
    "episode_kind": "chat_summary",
    "content": "real summary",
    "summarized_turns": ["t1", "t2"],
}


def _plan(**overrides):
    return plan_legacy_artifact({**BASE, **overrides})


@pytest.mark.parametrize("sources", [
    ["ep-1"],
    ["ep-1", "t2"],
    ["t1", "ep-1"],
    [" ep-1 "],
    ["t1", " ep-1", "t2"],
])
def test_self_source_blocks_plan(sources):
    plan = _plan(summarized_turns=sources)
    assert plan["status"] == "BLOCKED_INVALID_SOURCE_IDS"
    assert plan["writes_performed"] is False
    assert "provenance" not in plan


def test_padded_uuid_still_matches_plain_self_source():
    assert _plan(uuid=" ep-1 ", summarized_turns=["ep-1"])["status"] == \
        "BLOCKED_INVALID_SOURCE_IDS"


def test_l3_self_source_blocks_plan():
    plan = plan_legacy_artifact({
        "uuid": "prof-1", "episode_kind": "l3_profile",
        "content": "profile text", "derived_source_ids": ["src-1", "prof-1"],
    })
    assert plan["status"] == "BLOCKED_INVALID_SOURCE_IDS"


@pytest.mark.parametrize("sources", [
    ["ep-10"], ["ep-1x"], ["x-ep-1"], ["t1", "t2"], ["t1", " t1 ", "t2"],
])
def test_honest_near_miss_sources_stay_ready(sources):
    plan = _plan(summarized_turns=sources)
    assert plan["status"] == "READY"
    assert "ep-1" not in plan["source_ids"]


def _ready_plan(source_ids):
    provenance = build_provenance_record(
        kind="chat_summary", source_ids=source_ids,
        activity="chat_summary_synthesis", agent="fractal:summary",
        payload="real summary",
    )
    return {
        "uuid": "ep-1", "kind": "chat_summary", "status": "READY",
        "writes_performed": False, "source_ids": list(source_ids),
        "provenance": provenance,
    }


@pytest.mark.parametrize("sources", [["ep-1"], ["t1", " ep-1 "]])
def test_apply_refuses_self_source_before_write(sources):
    persist = AsyncMock(return_value={"status": "updated"})
    with patch("core.provenance_migration.persist_provenance_metadata", persist):
        with pytest.raises(ValueError, match="itself|self"):
            asyncio.run(apply_ready_plan(object(), _ready_plan(sources)))
    persist.assert_not_called()


def test_apply_honest_plan_still_applies():
    # Honest path is a plan minted from a scanned record: since the
    # plan-signature hardening a hand-assembled READY plan (even with a
    # correctly derived id) is refused, so mint via plan_legacy_artifact.
    persist = AsyncMock(return_value={"status": "updated"})
    with patch("core.provenance_migration.persist_provenance_metadata", persist):
        outcome = asyncio.run(apply_ready_plan(object(), _plan()))
    assert outcome["status"] == "APPLIED"
    assert outcome["writes_performed"] is True
    persist.assert_called_once()


def test_scan_reports_self_source_blocked_not_ready():
    row = {**BASE, "summarized_turns": ["ep-1"], "derived_source_ids": None,
           "provenance_id": None}

    class Result:
        records = [row]

    class Driver:
        async def execute_query(self, query):
            return Result()

    class Graphiti:
        driver = Driver()

    plans = asyncio.run(scan_legacy_derived(Graphiti()))
    assert [p["status"] for p in plans] == ["BLOCKED_INVALID_SOURCE_IDS"]
