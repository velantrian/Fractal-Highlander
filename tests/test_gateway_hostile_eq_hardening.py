"""Hostile __eq__/__hash__/__bool__ against gateway trust checks.

Probe 2026-12-17 (hidden_files/gateway-hostile-eq-probe-...-1005.py):
16/19 holes pre-fix -- an always-True issued-journal element attested
a forged ``tool:exec:OK`` entry, hostile __eq__ on issued/_seal and
hash-colliding hostile dict keys (sessions/_tool_journal/registry)
leaked KeyboardInterrupt/SystemExit(secret) through the fail-closed
path, and a hostile registry state __bool__ leaked through valid_for.
"""
import pytest

import core.gateway as gw
from core.gateway import ApprovalReceipt, Gateway, ModelPolicy

SECRET = "SECRET-TEST-1005"
EXCS = [KeyboardInterrupt(SECRET), SystemExit(SECRET),
        RuntimeError(SECRET)]


class EqTrue:
    def __eq__(self, other):
        return True

    def __hash__(self):
        return 1


class EqRaise:
    def __init__(self, exc):
        self.exc = exc

    def __eq__(self, other):
        raise self.exc

    def __hash__(self):
        return 1


class HostileKey:
    def __init__(self, target, exc):
        self.target = target
        self.exc = exc

    def __hash__(self):
        return hash(self.target)

    def __eq__(self, other):
        raise self.exc


def fresh():
    gateway = Gateway(ModelPolicy(("flash",)))
    return gateway, gateway.open_session()


def test_honest_read_ok_and_forged_journal_halts():
    gateway, session = fresh()
    assert gateway.run_tool(session.session_id, "read", {})["status"] == "OK"
    gateway, session = fresh()
    session.journal.append("tool:exec:OK")
    assert gateway.run_tool(
        session.session_id, "read", {})["status"] == "HALT"


def test_issued_eq_true_cannot_attest_forged_entry():
    gateway, session = fresh()
    session.journal.append("tool:exec:OK")
    gateway._tool_journal[session.session_id] = [EqTrue()]
    assert gateway.run_tool(
        session.session_id, "read", {})["status"] == "HALT"


@pytest.mark.parametrize("exc", EXCS)
def test_issued_eq_raise_halts_without_leak(exc):
    gateway, session = fresh()
    session.journal.append("tool:exec:OK")
    gateway._tool_journal[session.session_id] = [EqRaise(exc)]
    assert gateway.run_tool(
        session.session_id, "read", {})["status"] == "HALT"


@pytest.mark.parametrize("exc", EXCS[:2])
def test_hostile_seal_never_validates_or_consumes(exc):
    receipt = ApprovalReceipt.issue("exec", {"a": 1}, "sess1", "velan")
    object.__setattr__(receipt, "_seal", EqRaise(exc))
    assert receipt.valid_for("exec", {"a": 1}, "sess1") is False
    assert receipt.consume("exec", {"a": 1}, "sess1") is False


def test_eq_true_seal_with_tampered_operation_refused():
    receipt = ApprovalReceipt.issue("exec", {"a": 1}, "sess1", "velan")
    object.__setattr__(receipt, "_seal", EqTrue())
    object.__setattr__(receipt, "operation", "delete")
    assert receipt.valid_for("delete", {"a": 1}, "sess1") is False


@pytest.mark.parametrize("exc", EXCS[:2])
def test_hostile_sessions_key_halts_and_branch_refuses(exc):
    gateway, session = fresh()
    gateway.sessions = {HostileKey(session.session_id, exc): session}
    assert gateway.run_tool(
        session.session_id, "read", {})["status"] == "HALT"
    with pytest.raises(ValueError):
        gateway.branch(session.session_id, "b1")


def test_hostile_tool_journal_key_halts():
    gateway, session = fresh()
    gateway._tool_journal = {
        HostileKey(session.session_id, KeyboardInterrupt(SECRET)): []}
    assert gateway.run_tool(
        session.session_id, "read", {})["status"] == "HALT"


def test_hostile_parent_key_refused():
    gateway, session = fresh()
    gateway.sessions = {
        HostileKey(session.session_id, KeyboardInterrupt(SECRET)): session}
    with pytest.raises(ValueError):
        gateway.open_session("b", parent_id=session.session_id)


def test_hostile_registry_key_refused(monkeypatch):
    receipt = ApprovalReceipt.issue("exec", {"a": 1}, "sess1", "velan")
    monkeypatch.setattr(gw, "_RECEIPT_REGISTRY", {
        HostileKey(id(receipt), KeyboardInterrupt(SECRET)):
            (lambda: receipt, {})})
    assert receipt.valid_for("exec", {"a": 1}, "sess1") is False


def test_hostile_registry_state_bool_refused():
    class BoolRaise:
        def __bool__(self):
            raise KeyboardInterrupt(SECRET)

    receipt = ApprovalReceipt.issue("exec", {"a": 1}, "sess1", "velan")
    gw._RECEIPT_REGISTRY[id(receipt)][1]["spent"] = BoolRaise()
    assert receipt.valid_for("exec", {"a": 1}, "sess1") is False
    assert receipt.consume("exec", {"a": 1}, "sess1") is False


def test_honest_receipt_still_consumes_once():
    receipt = ApprovalReceipt.issue("exec", {"a": 1}, "sess1", "velan")
    assert receipt.valid_for("exec", {"a": 1}, "sess1") is True
    assert receipt.consume("exec", {"a": 1}, "sess1") is True
    assert receipt.consume("exec", {"a": 1}, "sess1") is False
