"""ApprovalReceipt mint/seal + empty-shell + session lineage + journal
DoS + manifest error leak + recency fail-closed (probe 2026-12-16).

Receipts were unauthenticated values: copy.copy before consume,
dataclasses.replace(used=False) after consume, and a direct
constructor with the computable sha256 args hash each attested a
one-time approval again. Only issue() may mint; clones, replaces,
direct constructions and object.__setattr__ tampering fail closed in
valid_for/consume. object.__new__ shells crashed fail-closed paths
with AttributeError instead of False/None/HALT. open_session accepted
a forged parent by key presence alone. run_tool rescanned a mutated
multi-million-entry journal before the cap. The manifest parser
echoed an unknown key (up to ~20k chars) into its error.
calculate_recency_days attested garbage/future dates as 0.0 "fresh";
unknown age is now math.inf, never fresh.
"""
import copy
import dataclasses
import hashlib
import json
import math
import time
from datetime import datetime, timedelta, timezone

import pytest

from core.datetime_utils import calculate_recency_days
from core.gateway import (
    ApprovalReceipt, Gateway, ModelPolicy, SandboxPolicy, SecretRef,
    Session, SkillManifest,
)

ARGS = {"cmd": "ls"}


def _issued(**kw):
    return ApprovalReceipt.issue("exec", ARGS, "s1", "velan",
                                 now=100, **kw)


def _args_digest(args):
    return hashlib.sha256(json.dumps(
        args, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# --- 1. receipt mint/seal -------------------------------------------------

def test_honest_issue_valid_consume_once_revoke():
    receipt = _issued()
    assert receipt.valid_for("exec", ARGS, "s1", now=101) is True
    assert receipt.consume("exec", ARGS, "s1", now=101) is True
    assert receipt.valid_for("exec", ARGS, "s1", now=101) is False
    assert receipt.consume("exec", ARGS, "s1", now=101) is False
    other = _issued()
    other.revoke()
    assert other.valid_for("exec", ARGS, "s1", now=101) is False
    assert other.consume("exec", ARGS, "s1", now=101) is False


def test_copy_clone_cannot_consume():
    receipt = _issued()
    clone = copy.copy(receipt)
    assert clone.valid_for("exec", ARGS, "s1", now=101) is False
    assert clone.consume("exec", ARGS, "s1", now=101) is False
    deep = copy.deepcopy(receipt)
    assert deep.consume("exec", ARGS, "s1", now=101) is False
    # The honest original is untouched by clone attempts.
    assert receipt.consume("exec", ARGS, "s1", now=101) is True


def test_replace_used_false_cannot_replay():
    receipt = _issued()
    assert receipt.consume("exec", ARGS, "s1", now=101) is True
    replay = dataclasses.replace(receipt, used=False)
    assert replay.valid_for("exec", ARGS, "s1", now=101) is False
    assert replay.consume("exec", ARGS, "s1", now=101) is False
    # replace before consume is a clone too, not a second approval.
    fresh = _issued()
    twin = dataclasses.replace(fresh)
    assert twin.consume("exec", ARGS, "s1", now=101) is False
    assert fresh.consume("exec", ARGS, "s1", now=101) is True


def test_direct_construction_with_computable_hash_not_approval():
    forged = ApprovalReceipt("exec", _args_digest(ARGS), "s1",
                             "mallory", 10 ** 10)
    assert forged.valid_for("exec", ARGS, "s1", now=101) is False
    assert forged.consume("exec", ARGS, "s1", now=101) is False
    # Copying every visible field of an honest receipt is still not it.
    honest = _issued()
    lookalike = ApprovalReceipt(
        honest.operation, honest.args_hash, honest.session_id,
        honest.approver, honest.expires_at, honest.receipt_id)
    assert lookalike.consume("exec", ARGS, "s1", now=101) is False
    assert honest.consume("exec", ARGS, "s1", now=101) is True


@pytest.mark.parametrize("field,value", [
    ("operation", "delete"),
    ("args_hash", _args_digest({"cmd": "rm"})),
    ("session_id", "s2"),
    ("approver", "mallory"),
    ("expires_at", 10 ** 10),
    ("receipt_id", "f" * 32),
])
def test_setattr_tampering_fails_closed(field, value):
    receipt = _issued()
    object.__setattr__(receipt, field, value)
    assert receipt.valid_for("exec", ARGS, "s1", now=101) is False
    assert receipt.consume("exec", ARGS, "s1", now=101) is False


def test_setattr_used_false_after_consume_cannot_replay():
    receipt = _issued()
    assert receipt.consume("exec", ARGS, "s1", now=101) is True
    object.__setattr__(receipt, "used", False)
    assert receipt.valid_for("exec", ARGS, "s1", now=101) is False
    assert receipt.consume("exec", ARGS, "s1", now=101) is False
    object.__setattr__(receipt, "revoked", False)
    assert receipt.consume("exec", ARGS, "s1", now=101) is False


def test_setattr_revoked_false_after_revoke_cannot_revive():
    receipt = _issued()
    receipt.revoke()
    object.__setattr__(receipt, "revoked", False)
    assert receipt.consume("exec", ARGS, "s1", now=101) is False


# --- 2. object.__new__ shells fail closed, never AttributeError -----------

def test_empty_receipt_shell_false_not_attribute_error():
    shell = object.__new__(ApprovalReceipt)
    assert shell.valid_for("exec", ARGS, "s1", now=101) is False
    assert shell.consume("exec", ARGS, "s1", now=101) is False


def test_empty_secret_ref_shell():
    shell = object.__new__(SecretRef)
    assert shell.masked() == "secret://invalid (value hidden)"
    assert shell.allows("api.example.com") is False


def test_empty_model_policy_shell_choose_none():
    assert object.__new__(ModelPolicy).choose("gpt-5") is None


def test_empty_skill_manifest_shell_validate_value_error():
    with pytest.raises(ValueError):
        object.__new__(SkillManifest).validate()


def test_empty_sandbox_shell_halts():
    result = object.__new__(SandboxPolicy).check_tool(
        "read", None, {}, "s1")
    assert result["status"] == "HALT"


def _gateway_with_session():
    gateway = Gateway(ModelPolicy(("gpt-5",)))
    return gateway, gateway.open_session()


def test_run_tool_empty_receipt_shell_halts():
    gateway, session = _gateway_with_session()
    result = gateway.run_tool(session.session_id, "exec", ARGS,
                              object.__new__(ApprovalReceipt))
    assert result["status"] == "HALT"


def test_run_tool_empty_session_shell_halts():
    gateway, session = _gateway_with_session()
    gateway.sessions[session.session_id] = object.__new__(Session)
    result = gateway.run_tool(session.session_id, "read", {})
    assert result["status"] == "HALT"


def test_run_tool_honest_receipt_still_runs_once():
    gateway, session = _gateway_with_session()
    receipt = ApprovalReceipt.issue("exec", ARGS, session.session_id,
                                    "velan")
    assert gateway.run_tool(session.session_id, "exec", ARGS,
                            receipt)["status"] == "OK"
    assert gateway.run_tool(session.session_id, "exec", ARGS,
                            receipt)["status"] == "HALT"
    clone_gateway, clone_session = _gateway_with_session()
    honest = ApprovalReceipt.issue("exec", ARGS, clone_session.session_id,
                                   "velan")
    assert clone_gateway.run_tool(clone_session.session_id, "exec", ARGS,
                                  copy.copy(honest))["status"] == "HALT"


# --- 3. forged session lineage ---------------------------------------------

def test_open_session_rejects_shell_parent():
    gateway, _ = _gateway_with_session()
    gateway.sessions["fake"] = object.__new__(Session)
    gateway._tool_journal["fake"] = []
    with pytest.raises(ValueError):
        gateway.open_session(parent_id="fake")


def test_open_session_rejects_plain_object_parent():
    gateway, _ = _gateway_with_session()
    gateway.sessions["fake"] = object()
    gateway._tool_journal["fake"] = []
    with pytest.raises(ValueError):
        gateway.open_session(parent_id="fake")


def test_open_session_rejects_parent_id_mismatch():
    gateway, session = _gateway_with_session()
    # Real Session, but stored under a key that is not its session_id.
    gateway.sessions["alias"] = session
    gateway._tool_journal["alias"] = []
    with pytest.raises(ValueError):
        gateway.open_session(parent_id="alias")


def test_open_session_rejects_parent_without_tool_journal():
    gateway, session = _gateway_with_session()
    del gateway._tool_journal[session.session_id]
    with pytest.raises(ValueError):
        gateway.open_session(parent_id=session.session_id)


def test_open_session_honest_parent_still_branches():
    gateway, session = _gateway_with_session()
    child = gateway.open_session("feature", parent_id=session.session_id)
    assert child.parent_id == session.session_id
    grandchild = gateway.branch(child.session_id, "sub")
    assert grandchild.parent_id == child.session_id


# --- 4. journal DoS: length cap before scan --------------------------------

def test_run_tool_oversized_journal_halts_without_full_scan():
    gateway, session = _gateway_with_session()
    session.journal = ["note"] * 2_000_000
    start = time.monotonic()
    result = gateway.run_tool(session.session_id, "read", {})
    elapsed = time.monotonic() - start
    assert result["status"] == "HALT"
    # Full rescan of 2M entries took ~3.6s in the probe; the length
    # check must reject before the loop.
    assert elapsed < 0.5


def test_run_tool_oversized_issued_journal_halts_without_full_scan():
    gateway, session = _gateway_with_session()
    gateway._tool_journal[session.session_id] = ["tool:read:OK"] * 2_000_000
    start = time.monotonic()
    result = gateway.run_tool(session.session_id, "read", {})
    assert result["status"] == "HALT"
    assert time.monotonic() - start < 0.5


# --- 5. manifest parser must not echo unknown key ---------------------------

def test_manifest_unknown_key_not_echoed():
    secret_key = "K" * 5000
    text = ("name: x\nversion: 1\nprovenance: p\ntests: t\n"
            f"{secret_key}: v")
    with pytest.raises(ValueError) as excinfo:
        SkillManifest.parse(text)
    assert secret_key not in str(excinfo.value)
    assert len(str(excinfo.value)) < 100


def test_manifest_honest_parse_still_works():
    manifest = SkillManifest.parse(
        "name: x\nversion: 1\nprovenance: p\ntests: t1, t2\n"
        "permissions: read")
    assert manifest.name == "x"
    assert manifest.tests == ("t1", "t2")


# --- 6. recency fail-closed --------------------------------------------------

def test_recency_garbage_and_future_are_inf_not_fresh():
    assert calculate_recency_days("garbage") == math.inf
    assert calculate_recency_days(None) == math.inf
    assert calculate_recency_days(object()) == math.inf
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)
    assert calculate_recency_days(
        now + timedelta(days=1), now=now) == math.inf
    assert calculate_recency_days("2099-01-01T00:00:00Z") == math.inf
    # An unparseable "now" is unknown age too, not freshness.
    assert calculate_recency_days(
        "2026-12-01T00:00:00Z", now="garbage") == math.inf


def test_recency_honest_now_zero_and_past_positive():
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)
    assert calculate_recency_days(now, now=now) == 0.0
    assert calculate_recency_days(
        now - timedelta(days=14), now=now) == 14.0
