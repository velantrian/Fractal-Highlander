"""Separator/dot twins, driver boundary, settlement/ingest caps.

Strazh probe 2026-12-16 16:37: chat/ingest/settlement/provenance_persistence
accepted dash/dot look-alike twins that identity/instance/provenance refuse;
ingest/provenance_persistence leaked raw driver errors (secret in URI) and
had no internal timeout; settlement _candidates pulled unbounded content and
explain_settlement echoed unbounded audit fields; ingest normalised NFC
before any raw length cap.
"""
import asyncio
import time
from types import SimpleNamespace

import pytest
from neo4j.exceptions import ConstraintError

from core import chat_persistence as chat
from core import ingest_atomicity as ing
from core import provenance_persistence as pp
from core import settlement as st

SEP = "velan\u2010x"       # hyphen look-alike of velan-x
DOT = "ep\u00b71"         # middle-dot look-alike of ep.1
SECRET = "bolt://neo4j:SECRET_PW@host:7687"


# ---------------------------------------------------------------- separator
@pytest.mark.parametrize("twin", [SEP, DOT, "velan\u2013x", "velan\u2212x",
                                  "velan\u02cdx", "o\u2019neil", "ep\u20271",
                                  "ep\u22c51"])
def test_chat_require_id_refuses_separator_dot_twins(twin):
    with pytest.raises(ValueError):
        chat._require_id(twin, "user_id")


def test_chat_require_id_honest_separators_stay():
    for honest in ("velan-x", "ep.1", "o'neil", "user_name", "col\u00b7la"):
        # col·la: Catalan ela geminada is orthography, not a dot twin.
        assert chat._require_id(honest, "user_id") == honest


@pytest.mark.parametrize("twin", [SEP, DOT, "personal\u2013x", "fp\u20271"])
def test_ingest_claim_key_and_clean_id_refuse_twins(twin):
    with pytest.raises(ValueError):
        ing.claim_key(twin, "fp1")
    with pytest.raises(ValueError):
        ing.claim_key("personal", twin)
    with pytest.raises(ValueError):
        ing._clean_id(twin, "episode_uuid")


def test_ingest_honest_separators_stay():
    assert ing.claim_key("personal-x", "fp.1") == "personal-x:fp.1"
    assert ing._clean_id(" ep-1.2 ", "episode_uuid") == "ep-1.2"


@pytest.mark.parametrize("twin", [SEP, DOT, "anne\u2010marie", "o\u2019neil"])
def test_settlement_clean_id_label_refuse_twins(twin):
    assert st._clean_id(twin, 500) is None
    assert st._clean_label(twin, 200) is None


def test_settlement_honest_labels_and_decision_hash():
    assert st._clean_id("velan-x", 500) == "velan-x"
    assert st._clean_label("Anne-Marie", 200) == "Anne-Marie"
    assert st._clean_label("O'Neil", 200) == "O'Neil"
    with pytest.raises(ValueError):
        st.decision_hash("chat", "k1", "personal", "no_write",
                         "Anne\u2010Marie", "operator_attestation",
                         "evidence-1", [])
    assert len(st.decision_hash("chat", "k1", "personal", "no_write",
                                "Anne-Marie", "operator_attestation",
                                "evidence-1", [])) == 64


def test_provenance_persistence_label_and_source_ids_refuse_twins():
    with pytest.raises(ValueError):
        pp._label("owner\u2010agent", "provenance_agent")
    with pytest.raises(ValueError):
        pp._label(DOT, "provenance_id", identifier=True)
    with pytest.raises(ValueError):
        pp._label("mig\u2013ration", "provenance_activity")
    with pytest.raises(ValueError):
        pp._source_ids(["src-1", "src\u20101"])
    with pytest.raises(ValueError):
        pp._source_ids(["ep.1", "ep\u00b71"])
    # Probe 1b: invisible Mongolian FVS twin, refused by identity/provenance.
    with pytest.raises(ValueError):
        pp._label("velan\u180b", "provenance_agent")
    with pytest.raises(ValueError):
        pp._label("velan\u180b", "provenance_id", identifier=True)


def test_provenance_persistence_honest_labels_stay():
    assert pp._label("owner-agent", "provenance_agent") == "owner-agent"
    assert pp._label("ep.1", "provenance_id", identifier=True) == "ep.1"
    assert pp._source_ids(["src-1", "ep.1"]) == ["src-1", "ep.1"]


# ------------------------------------------------------------------- driver
class _Res:
    def __init__(self, records):
        self.records = records


class _BoomG:
    class driver:
        @staticmethod
        async def execute_query(*a, **kw):
            raise RuntimeError(SECRET)


def _assert_clean(exc):
    assert "SECRET_PW" not in str(exc)
    assert "bolt://" not in str(exc)


def test_ingest_driver_error_sanitised():
    for coro in (
            ing.ensure_ingest_claim_constraint(_BoomG()),
            ing.read_ingest_claim(_BoomG(), group_id="g", fingerprint="f"),
            ing.mark_ingest_claim_failed(
                _BoomG(), group_id="g", fingerprint="f", token="t1",
                error_type="Boom"),
            ing.classify_episode_origin(
                _BoomG(), episode_uuid="ep1", origin_class="owner")):
        with pytest.raises(RuntimeError) as ei:
            asyncio.run(coro)
        _assert_clean(ei.value)


def test_provenance_driver_error_sanitised():
    for coro in (
            pp.persist_provenance_metadata(
                _BoomG(), "ep1", {"provenance_agent": "owner"}),
            pp.persist_provenance_metadata(_BoomG(), "ep1", {})):
        with pytest.raises(RuntimeError) as ei:
            asyncio.run(coro)
        _assert_clean(ei.value)


def test_ingest_constraint_error_type_preserved_but_sanitised():
    class G:
        class driver:
            @staticmethod
            async def execute_query(*a, **kw):
                raise ConstraintError(SECRET)
    with pytest.raises(ConstraintError) as ei:
        asyncio.run(ing.ensure_ingest_claim_constraint(G()))
    _assert_clean(ei.value)


def test_acquire_constraint_conflict_still_returns_none(monkeypatch):
    # Honest path acquire relies on: ConstraintError from the claim CREATE
    # means "existing claim", discard probe finds nothing -> None.
    async def no_constraints(graphiti):
        return None
    monkeypatch.setattr(ing, "ensure_erasure_constraints", no_constraints)
    calls = []

    class Driver:
        async def execute_query(self, query, **kw):
            calls.append(query)
            if "CREATE CONSTRAINT" in query:
                return _Res([])
            if "CREATE (c:FractalIngestClaim" in query:
                raise ConstraintError(SECRET)
            return _Res([])  # discard probe: nothing discarded
    g = SimpleNamespace(driver=Driver())
    assert asyncio.run(ing.acquire_ingest_claim(
        g, group_id="g", fingerprint="f")) is None


class _HangG:
    class driver:
        @staticmethod
        async def execute_query(*a, **kw):
            await asyncio.sleep(10)
            return _Res([{"uuid": "ep1"}])


class _SwallowG:
    class driver:
        @staticmethod
        async def execute_query(*a, **kw):
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                return _Res([{"uuid": "ep1"}])  # forged late success


@pytest.mark.parametrize("module,make", [
    (ing, lambda g: ing.ensure_ingest_claim_constraint(g)),
    (pp, lambda g: pp.persist_provenance_metadata(
        g, "ep1", {"provenance_agent": "owner"})),
])
@pytest.mark.parametrize("graphiti", [_HangG(), _SwallowG()])
def test_driver_hang_bounded_internally(module, make, graphiti, monkeypatch):
    monkeypatch.setattr(module, "QUERY_TIMEOUT_SECONDS", 0.2, raising=False)
    start = time.monotonic()
    with pytest.raises(RuntimeError) as ei:
        asyncio.run(asyncio.wait_for(make(graphiti), timeout=3))
    assert time.monotonic() - start < 3
    _assert_clean(ei.value)


def test_driver_honest_paths_unchanged():
    class Driver:
        async def execute_query(self, query, **kw):
            return _Res([{"uuid": "ep1"}])
    g = SimpleNamespace(driver=Driver())
    out = asyncio.run(pp.persist_provenance_metadata(
        g, "ep1", {"provenance_agent": "owner-agent"}))
    assert out == {"status": "updated", "episode_uuid": "ep1"}

    class Empty:
        async def execute_query(self, query, **kw):
            return _Res([])
    g2 = SimpleNamespace(driver=Empty())
    # classify: no record is the honest LookupError, not a driver error.
    with pytest.raises(LookupError):
        asyncio.run(ing.classify_episode_origin(
            g2, episode_uuid="ep1", origin_class="owner"))
    with pytest.raises(LookupError):
        asyncio.run(pp.persist_provenance_metadata(
            g2, "ep1", {"provenance_agent": "owner"}))


# ------------------------------------------------------------- ingest raw cap
def test_ingest_raw_length_cap_before_normalisation():
    # Huge padding used to be NFC-normalised/stripped whole, then accepted.
    with pytest.raises(ValueError):
        ing._clean_id(" " * 100_000 + "ep1", "episode_uuid")
    with pytest.raises(ValueError):
        ing._clean_part("a" * 5_000_000, "group_id")
    # Honest decomposed spelling still folds to the canonical id.
    assert ing._clean_id("cafe\u0301-1", "episode_uuid") == "caf\u00e9-1"


# --------------------------------------------------------------- settlement
def _att():
    return {"proof_key": "0" * 64, "since": "2026-01-01",
            "group_id": "personal"}


def test_candidates_query_bounded_and_overflow_fail_closed(monkeypatch):
    rows = [{"uuid": f"ep{i}", "content": "x" * 100_000,
             "created_at": "2026-01-01"} for i in range(2000)]
    seen = {}

    async def fake_rows(graphiti, q, **kw):
        seen["q"] = q
        return rows
    monkeypatch.setattr(st, "_rows", fake_rows)
    with pytest.raises(RuntimeError):
        asyncio.run(st._candidates(object(), "chat", "k1", _att()))
    assert "LIMIT" in seen["q"]
    assert "substring" in seen["q"]


def test_candidates_total_content_cap_before_hashing(monkeypatch):
    # Row count is modest, total content is not: refuse, never hash it all
    # and never silently truncate the decision to the scanned prefix.
    rows = [{"uuid": f"ep{i}", "content": "x" * 100_000,
             "created_at": "2026-01-01"} for i in range(300)]

    async def fake_rows(graphiti, q, **kw):
        return rows
    monkeypatch.setattr(st, "_rows", fake_rows)
    with pytest.raises(RuntimeError):
        asyncio.run(st._candidates(object(), "chat", "k1", _att()))


def test_candidates_oversized_content_row_fail_closed(monkeypatch):
    rows = [{"uuid": "ep1", "content": "x" * 10, "content_size": 5_000_000,
             "created_at": "2026-01-01"}]

    async def fake_rows(graphiti, q, **kw):
        return rows
    monkeypatch.setattr(st, "_rows", fake_rows)
    with pytest.raises(RuntimeError):
        asyncio.run(st._candidates(object(), "chat", "k1", _att()))


def test_candidates_honest_match_still_found(monkeypatch):
    import hashlib
    text = "hello settlement"
    att = _att()
    att["proof_key"] = hashlib.sha256(text.encode()).hexdigest()
    rows = [{"uuid": "ep1", "content": text, "content_size": len(text),
             "created_at": "2026-01-01"},
            {"uuid": "ep2", "content": "other", "content_size": 5,
             "created_at": "2026-01-01"}]

    async def fake_rows(graphiti, q, **kw):
        return rows
    monkeypatch.setattr(st, "_rows", fake_rows)
    out = asyncio.run(st._candidates(object(), "chat", "k1", att))
    assert [r["uuid"] for r in out] == ["ep1"]


def test_settle_no_write_candidate_overflow_is_explicit_refusal(monkeypatch):
    att = {"group_id": "personal", "state": "OPEN", "proof_key": "0" * 64,
           "recorded": None, "since": "2026-01-01", "audit": None,
           "dh": None, "rev": 0, "attempted": True, "settled": False,
           "old_enough": True, "valid_state": True}

    async def fake_load(g, kind, key):
        return dict(att)

    async def fake_rows(graphiti, q, **kw):
        return [{"uuid": f"ep{i}", "content": "x" * 100_000,
                 "created_at": "2026-01-01"} for i in range(2000)]
    monkeypatch.setattr(st, "_load", fake_load)
    monkeypatch.setattr(st, "_rows", fake_rows)
    out = asyncio.run(st.settle_unsettled_write(
        object(), kind="chat", key="k1", group_id="personal",
        outcome="no_write", decided_by="alice",
        basis_kind="operator_attestation", evidence_ref="ref-12345"))
    assert out["settled"] is False
    assert out["refused"] == "candidate_scan_too_large"


def test_explain_echo_fields_capped(monkeypatch):
    big = "S" * 1_000_000
    att = {"group_id": "personal", "state": "OPEN", "proof_key": "x",
           "recorded": None, "since": "2026", "audit": "a1", "dh": "d",
           "rev": 0, "attempted": True, "settled": True,
           "old_enough": True, "valid_state": False}

    async def fake_load(g, kind, key):
        return att

    async def fake_rows(graphiti, q, **kw):
        if "FractalSettlementAudit" in q:
            return [{"a": {"audit_id": "a1", "group_id": "personal",
                           "status": "COMMITTED", "outcome": "no_write",
                           "decided_by": big, "evidence_ref": big,
                           "basis_kind": "operator_attestation",
                           "episode_uuids": [], "link_proof": "[]",
                           "decision_hash": "d", "forged_extra": big}}]
        return []
    monkeypatch.setattr(st, "_load", fake_load)
    monkeypatch.setattr(st, "_rows", fake_rows)
    out = asyncio.run(st.explain_settlement(object(), kind="chat", key="k1"))
    audit = out["audits"][0]
    assert audit["decided_by"] is None or len(audit["decided_by"]) <= 200
    assert audit["evidence_ref"] is None or len(audit["evidence_ref"]) <= 500
    assert "forged_extra" not in audit or len(str(audit["forged_extra"])) <= 500
    assert out["basis_verified"] is False


def test_explain_huge_link_proof_not_parsed_wholesale(monkeypatch):
    att = {"group_id": "personal", "state": "OPEN", "proof_key": "x",
           "recorded": None, "since": "2026", "audit": "a1", "dh": "d",
           "rev": 0, "attempted": True, "settled": True,
           "old_enough": True, "valid_state": False}

    async def fake_load(g, kind, key):
        return att

    async def fake_rows(graphiti, q, **kw):
        if "FractalSettlementAudit" in q:
            return [{"a": {"audit_id": "a1", "group_id": "personal",
                           "status": "COMMITTED", "outcome": "contained",
                           "decided_by": "alice", "evidence_ref": None,
                           "basis_kind": None, "episode_uuids": ["u1"],
                           "link_proof": "[" + " " * 5_000_000 + "]",
                           "decision_hash": "d"}}]
        return []
    monkeypatch.setattr(st, "_load", fake_load)
    monkeypatch.setattr(st, "_rows", fake_rows)
    out = asyncio.run(st.explain_settlement(object(), kind="chat", key="k1"))
    assert {"link_proof_corrupt": True} in out["audits"][0]["checks"]
    assert out["basis_verified"] is False
