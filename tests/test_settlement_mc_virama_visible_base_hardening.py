"""Visible-base / Mc-virama hardening for manual settlement.

Punctuation-only key/group/decided_by/evidence_ref ("...", "---", "$")
attested a phantom attempt, group, decider and evidence reference, and
Mc viramas minted invisible twin keys/groups/deciders beside the real
attempt -- the same twins authorship/read_receipts already refuse.
"""
import asyncio

import pytest

from core.settlement import (
    _clean_id,
    _clean_label,
    cancel_pending_settlement,
    decision_hash,
    explain_settlement,
    settle_unsettled_write,
)

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235",
           "\U0001134d", "\U000116b6", "\U0001193d"]
PHANTOMS = ["...", "---", "___", "!!!", "$", "///", "…"]


@pytest.mark.parametrize("virama", VIRAMAS)
def test_mc_virama_twin_id_and_label_refused(virama):
    assert _clean_id("owner" + virama, 256) is None
    assert _clean_label("Велан" + virama, 200) is None


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_punctuation_only_id_and_label_refused(phantom):
    assert _clean_id(phantom, 256) is None
    assert _clean_label(phantom, 200) is None


@pytest.mark.parametrize("honest", ["velan", "user-1", "42", "Велан",
                                    "café", "क\u093f", "$100", "☀"])
def test_honest_id_and_label_kept(honest):
    assert _clean_id(honest, 256) == honest
    assert _clean_label(honest, 200) == honest


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_decision_hash_refuses_phantom_fields(phantom):
    with pytest.raises(ValueError):
        decision_hash("ingest", phantom, "group-1", "no_write",
                      "Велан", "operator_attestation", "log-1", [])
    with pytest.raises(ValueError):
        decision_hash("ingest", "key-1", phantom, "no_write",
                      "Велан", "operator_attestation", "log-1", [])
    with pytest.raises(ValueError):
        decision_hash("ingest", "key-1", "group-1", "no_write",
                      phantom, "operator_attestation", "log-1", [])
    with pytest.raises(ValueError):
        decision_hash("ingest", "key-1", "group-1", "no_write",
                      "Велан", "operator_attestation", phantom, [])


@pytest.mark.parametrize("virama", VIRAMAS)
def test_decision_hash_refuses_virama_twin(virama):
    with pytest.raises(ValueError):
        decision_hash("ingest", "key-1" + virama, "group-1", "no_write",
                      "Велан", "operator_attestation", "log-1", [])


def test_honest_decision_hash_stable():
    h = decision_hash("ingest", "key-1", "group-1", "no_write",
                      " Велан ", "operator_attestation", "log-1", [])
    assert h == decision_hash("ingest", "key-1", "group-1", "no_write",
                              "Велан", "operator_attestation", "log-1", [])


class _NoDriver:
    """Any driver touch is a failure: refusal must precede writes/reads."""

    def __getattr__(self, name):
        raise AssertionError(f"driver touched: {name}")


@pytest.mark.parametrize("phantom", PHANTOMS[:3])
def test_settle_phantom_refused_before_driver(phantom):
    result = asyncio.run(settle_unsettled_write(
        _NoDriver(), kind="ingest", key=phantom, group_id="group-1",
        outcome="no_write", decided_by="Велан",
        basis_kind="operator_attestation", evidence_ref="log-1",
        episode_uuids=[]))
    assert result["settled"] is False


def test_cancel_and_explain_virama_twin_refused_before_driver():
    cancelled = asyncio.run(cancel_pending_settlement(
        _NoDriver(), kind="ingest", key="key-1\ua9c0",
        cancelled_by="Велан"))
    assert cancelled["settled"] is False
    explained = asyncio.run(explain_settlement(
        _NoDriver(), kind="ingest", key="..."))
    assert explained.get("settled") is not True
