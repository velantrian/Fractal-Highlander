"""A hand-assembled READY plan must not stamp forged provenance.

Re-deriving provenance_id from the plan's own fields only checks the
plan's arithmetic: provenance_id() is public, so a forged plan with
ghost sources and a digest of content the episode never had re-derives
cleanly. Only plans minted by plan_legacy_artifact/scan in this process
carry the signature apply_ready_plan requires.
"""

import asyncio
import copy
import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.provenance import provenance_id
from core.provenance_migration import apply_ready_plan, plan_legacy_artifact

RECORD = {
    "uuid": "summary-1",
    "episode_kind": "chat_summary",
    "content": "real summary",
    "summarized_turns": ["t1", "t2"],
    "provenance_id": None,
}


def _graphiti():
    driver = SimpleNamespace(
        execute_query=AsyncMock(
            return_value=SimpleNamespace(records=[{"uuid": "summary-1"}])
        )
    )
    return SimpleNamespace(driver=driver), driver


def _hand_assembled():
    digest = hashlib.sha256(b"content the episode never had").hexdigest()
    pid = provenance_id(
        kind="chat_summary", source_ids=["ghost-source-1"],
        activity="chat_summary_synthesis", agent="fractal:summary",
        payload_digest=digest,
    )
    return {
        "status": "READY", "kind": "chat_summary", "uuid": "summary-1",
        "source_ids": ["ghost-source-1"], "writes_performed": False,
        "provenance": {
            "provenance_id": pid, "activity": "chat_summary_synthesis",
            "agent": "fractal:summary", "payload_sha256": digest,
            "source_ids": ["ghost-source-1"], "authoritative_fact": False,
        },
    }


def test_hand_assembled_plan_with_correct_id_is_rejected_before_write():
    graphiti, driver = _graphiti()
    with pytest.raises(ValueError, match="signature"):
        asyncio.run(apply_ready_plan(graphiti, _hand_assembled()))
    driver.execute_query.assert_not_called()


def test_tampered_minted_plan_is_rejected_before_write():
    plan = plan_legacy_artifact(dict(RECORD))
    assert plan["status"] == "READY"
    for mutate in (
        lambda p: p.update(uuid="other-episode"),
        lambda p: p.update(source_ids=["t1", "ghost"]),
        lambda p: p["provenance"].update(payload_sha256="b" * 64),
        lambda p: p.pop("plan_signature", None),
        lambda p: p.update(plan_signature="0" * 64),
        lambda p: p.update(plan_signature=123),
    ):
        tampered = copy.deepcopy(plan)
        mutate(tampered)
        graphiti, driver = _graphiti()
        with pytest.raises(ValueError):
            asyncio.run(apply_ready_plan(graphiti, tampered))
        driver.execute_query.assert_not_called()


def test_minted_plan_still_applies():
    plan = plan_legacy_artifact(dict(RECORD))
    graphiti, driver = _graphiti()
    applied = asyncio.run(apply_ready_plan(graphiti, plan))
    assert applied["status"] == "APPLIED"
    assert applied["writes_performed"] is True
    driver.execute_query.assert_called_once()
