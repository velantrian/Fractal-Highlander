"""contracts_v6 hardening: invisible/blank twins, forged types, ledger tamper.

Foundation is memory/provenance/verifier/Observer/permission boundaries;
databases are interchangeable tools. Neo4j not required (Velan 2026-12-15).
"""
import pytest

from core.agent_v6 import AgentV6, CorpusRecord
from core.contracts_v6 import (
    REPAIR_ROUTING, AtomicClaim, CalcTrace, ContradictionEntry,
    ErrorCode, ObserverLedger, OpaqueIdMap, OperandRef, ReadSpanInput,
    ReadSpanOutput, RepairFeedback, RunCalcInput, RunCalcOutput, SearchHit,
    SearchIndexInput, SentenceSpan, SubmitVerdictInput, SubmitVerdictOutput,
    adapt_schema_for_provider,
)
from core.verifier import Source

BLANKS = ["\u2800", "\ufffc", "\u115f", "\u3164", "\ue000", "\ufdd0", "\u200b", "\u202e"]


class EvilStr(str):
    def __hash__(self):
        return hash("DOC-1")

    def __eq__(self, other):
        return True


def ledger(**kw):
    return ObserverLedger("t1", "goal", "velan:x", "NORMAL", **kw)


# --- OpaqueIdMap -----------------------------------------------------------

def test_opaque_register_roundtrip_and_dedupe():
    m = OpaqueIdMap()
    assert m.register("DOC-1") == "SRC-001"
    assert m.register("DOC-1") == "SRC-001"
    assert m.register("DOC-2") == "SRC-002"
    assert m.to_real("SRC-001") == "DOC-1"
    assert m.to_real("SRC-001:S1") == "DOC-1"
    assert m.to_opaque("DOC-2") == "SRC-002"


@pytest.mark.parametrize("bad", ["", "///", None, 123, True] + [f"DOC-1{b}" for b in BLANKS] + BLANKS)
def test_opaque_register_rejects_blank_twin_and_forged(bad):
    with pytest.raises(ValueError):
        OpaqueIdMap().register(bad)


def test_opaque_evil_str_cannot_alias_existing():
    m = OpaqueIdMap()
    m.register("DOC-1")
    with pytest.raises(ValueError):
        m.register(EvilStr("GUEST-SECRET"))


@pytest.mark.parametrize("bad", [None, 1, "src-001", "SRC-1", "SRC-001:evil", "SRC-001:S0",
                                 "SRC-001\u2800", "DOC-1", ""])
def test_opaque_to_real_malformed_is_none_not_crash(bad):
    m = OpaqueIdMap()
    m.register("DOC-1")
    assert m.to_real(bad) is None


def test_opaque_tampered_map_fails_closed():
    m = OpaqueIdMap()
    m.register("PUBLIC")
    m._opaque_to_real["SRC-001"] = "GUEST-SECRET"
    with pytest.raises(ValueError):
        m.to_real("SRC-001")


# --- Input/output contract invariants --------------------------------------

@pytest.mark.parametrize("make", [
    lambda: SearchIndexInput("\u2800"),
    lambda: SearchIndexInput("q", True),
    lambda: SearchIndexInput("q", 10 ** 9),
    lambda: ReadSpanInput("REAL-ID"),
    lambda: ReadSpanInput("SRC-001", 5, 2),
    lambda: ReadSpanInput("SRC-001", 0),
    lambda: OperandRef("a;evil", "SRC-001:S1", "1"),
    lambda: OperandRef("a", "REAL-ID", "1"),
    lambda: RunCalcInput("eval", "a", (), "usd"),
    lambda: RunCalcInput("sum", "a", (), "parsec"),
    lambda: AtomicClaim("x", "SOURCE", ()),
    lambda: AtomicClaim("x", "NOT_FOUND", ("SRC-001:S1",)),
    lambda: AtomicClaim("x", "ADMIN", ()),
    lambda: AtomicClaim("\u2800", "INFERRED", ()),
    lambda: AtomicClaim("x", "SOURCE", ("SRC-001:S1", "SRC-001:S1")),
    lambda: SubmitVerdictInput("MAYBE", "a", ()),
    lambda: SubmitVerdictInput("CONFIRMED", "a", ()),
    lambda: SubmitVerdictInput("UNKNOWN", "\u2800", ()),
    lambda: SearchHit("SRC-001", "s", "", "derived", True, 1),
    lambda: SearchHit("SRC-001", "s", "2026-13-40", "primary", False, 1),
    lambda: SentenceSpan("SRC-001:S9", 1, "text."),
    lambda: SentenceSpan("SRC-001:S1", 1, "\u2800"),
    lambda: ReadSpanOutput("SRC-001", "", "primary", True, True, ()),
    lambda: ReadSpanOutput("SRC-002", "", "primary", False, False,
                            (SentenceSpan("SRC-001:S1", 1, "text."),),
                            total_sentences_in_doc=1),
    lambda: CalcTrace("CALC-01", "a", (), "NaN", "usd", True),
    lambda: CalcTrace("CALC-01", "a", (("a", "SRC-001:S1", "1", "parsec"),), "1", "usd", True),
    lambda: RunCalcOutput(True, error_code="ERR_CALC_SYNTAX"),
    lambda: RunCalcOutput(False),
    lambda: RepairFeedback(9, 3, "ERR_UNGROUNDED_ANSWER", "answer", (),
                           "fix", "EMIT_UNKNOWN", False, "0" * 16),
    lambda: RepairFeedback(1, 3, "ERR_X", "answer", (), "fix", "EMIT_UNKNOWN", False, "zz"),
    lambda: SubmitVerdictOutput(False, "UNKNOWN", ()),
    lambda: SubmitVerdictOutput(True, "UNKNOWN", ("SRC-001", "SRC-001")),
    lambda: ContradictionEntry("k", "SRC-001", "", "a", "SRC-001", "", "b"),
    lambda: ContradictionEntry("k", "SRC-001", "", "a", "SRC-002", "", "b", "superseded"),
    lambda: ContradictionEntry("k\u2800", "SRC-001", "", "a", "SRC-002", "", "b"),
])
def test_contract_invariants_reject_forged(make):
    with pytest.raises(ValueError):
        make()


def test_source_claim_with_calc_id_is_legit_host_bind():
    claim = AtomicClaim("Длина 135 метров", "SOURCE", (), "CALC-01")
    assert claim.calc_id == "CALC-01"


def test_calc_missing_operands_trace_empty_result_is_legit():
    trace = CalcTrace("CALC-01", "a+b", (("a", "SRC-001:S1", "1", "dimensionless"),),
                      "", "usd", True, ("SRC-002:S1",))
    assert trace.result_value == ""


# --- ObserverLedger --------------------------------------------------------

@pytest.mark.parametrize("kw", [
    {"mode": "ADMIN"}, {"goal": "\u2800"}, {"owner_scope": "velan\u2800:x"},
    {"model_calls_used": -100}, {"max_model_calls": True},
])
def test_ledger_rejects_forged_scalars(kw):
    args = {"task_id": "t1", "goal": "goal", "owner_scope": "velan:x", "mode": "NORMAL"}
    args.update(kw)
    with pytest.raises(ValueError):
        ObserverLedger(**args)


def test_ledger_record_methods_validate():
    led = ledger()
    led.record_query("бюджет")
    led.record_read_span("SRC-001", 1, 2)
    led.record_open_question("что дальше?")
    for bad in (lambda: led.record_query("\u2800"),
                lambda: led.record_query("q" * 30000),
                lambda: led.record_read_span("REAL-ID", 1, 2),
                lambda: led.record_read_span("SRC-001", 10, 2),
                lambda: led.record_read_span("SRC-001\u2800", 1, 2),
                lambda: led.record_open_question("///"),
                lambda: led.record_contradiction(object())):
        with pytest.raises(ValueError):
            bad()


def test_ledger_forged_eq_cannot_block_contradiction():
    class Forged:
        def __eq__(self, other):
            return True

        def __hash__(self):
            return 1

    led = ledger()
    led.contradictions.append(Forged())
    entry = ContradictionEntry("k", "SRC-001", "", "a", "SRC-002", "", "b")
    with pytest.raises(ValueError):  # tampered state fails closed, never attests
        led.record_contradiction(entry)


def test_ledger_mutated_calls_do_not_inflate_tail():
    led = ledger(max_model_calls=3)
    led.model_calls_used = -100
    with pytest.raises(ValueError):
        led.to_variable_tail()


def test_ledger_tail_sanitizes_projection():
    led = ObserverLedger("t1", "goal", "velan:x", "SHORT", max_model_calls=3)
    led.record_query("бюджет")
    tail = led.to_variable_tail()
    assert tail["runtime_mode"] == "SHORT"
    assert tail["max_answer_chars"] == 300
    assert tail["observer_ledger"]["calls_remaining"] == 3


def test_fingerprint_sees_contradiction_swap_taint_and_retrieval():
    led = ledger()
    led.record_contradiction(
        ContradictionEntry("k", "SRC-001", "", "a", "SRC-002", "", "b"))
    fp1 = led.evidence_fingerprint()
    led.contradictions[0] = ContradictionEntry(
        "other", "SRC-009", "", "x", "SRC-010", "", "y", "superseded", "SRC-009")
    assert led.evidence_fingerprint() != fp1
    fp2 = led.evidence_fingerprint()
    led.tainted_src_ids.append("SRC-001")
    assert led.evidence_fingerprint() != fp2
    fp3 = led.evidence_fingerprint()
    led.retrieved_src_ids.append("SRC-002")
    assert led.evidence_fingerprint() != fp3


def _candidate():
    return SubmitVerdictInput(
        "CONFIRMED", "Бюджет $1.",
        (AtomicClaim("Бюджет $1.", "SOURCE", ("SRC-001:S1",)),))


def test_candidate_hash_revalidates_mutated_candidate():
    sub = _candidate()
    assert len(ObserverLedger.candidate_hash(sub)) == 16
    object.__setattr__(sub, "verdict", "MAYBE")
    with pytest.raises(ValueError):
        ObserverLedger.candidate_hash(sub)


def test_should_block_repair_duplicate_no_new_info_and_forged():
    led = ledger()
    sub = _candidate()
    led.last_feedback = RepairFeedback(
        1, 3, "ERR_CALC_MISSING_OPERANDS", "claims", (), "read more",
        "READ_MISSING_SPAN", True, ObserverLedger.candidate_hash(sub))
    led.last_evidence_fingerprint = led.evidence_fingerprint()
    assert led.should_block_repair_submit(sub) == "ERR_REPAIR_DUPLICATE_CANDIDATE"
    other = SubmitVerdictInput(
        "UNKNOWN", "Не знаю.",
        (AtomicClaim("Не найдено.", "NOT_FOUND", ()),))
    assert led.should_block_repair_submit(other) == "ERR_REPAIR_NO_NEW_INFO"
    led.record_read_span("SRC-001", 1, 1)
    assert led.should_block_repair_submit(other) is None
    object.__setattr__(other, "verdict", "MAYBE")
    assert led.should_block_repair_submit(other) == "ERR_INVALID_JSON_SCHEMA"


# --- Schema sanitizer + routing --------------------------------------------

def test_adapt_schema_strips_and_copies():
    schema = {"$schema": "x", "type": "object", "default": 1,
              "properties": {"a": {"type": "string", "additionalProperties": False}}}
    out = adapt_schema_for_provider(schema)
    assert out == {"type": "object", "properties": {"a": {"type": "string"}}}
    assert schema["default"] == 1


def test_adapt_schema_rejects_cyclic_deep_twin_and_forged():
    cyclic = {}
    cyclic["self"] = cyclic
    deep = cur = {}
    for _ in range(200):
        cur["a"] = {}
        cur = cur["a"]
    for bad in (cyclic, deep,
                {"additionalProperties\u2800": False},
                {"enum": ("a", "b")},
                {"x": float("nan")},
                {"x": b"bytes"}):
        with pytest.raises(ValueError):
            adapt_schema_for_provider(bad)


def test_repair_routing_complete_and_immutable():
    assert set(REPAIR_ROUTING) == set(ErrorCode.__args__)
    with pytest.raises(TypeError):
        REPAIR_ROUTING["ERR_POLICY_DENIED"] = ("EMIT_UNKNOWN", False)


def test_import_star_does_not_leak_modules():
    namespace = {}
    exec("from core.contracts_v6 import *", namespace)
    assert "hashlib" not in namespace and "json" not in namespace
    assert "ObserverLedger" in namespace


# --- Agent dispatch: malformed model call repairs instead of crashing -----

def test_agent_malformed_tool_call_gets_schema_error_then_recovers():
    records = [CorpusRecord(
        Source("DOC-1", "Пилотный бюджет Gemini — не более $1."), "DOC-1")]
    packets = []

    def model(packet):
        packets.append(packet)
        if len(packets) == 1:
            return {"tool_calls": [{"name": "submit_verdict", "args": {
                "verdict": "CONFIRMED", "answer": "Бюджет $1.",
                "claims": [{"claim": "Бюджет $1.", "provenance": "SOURCE",
                            "evidence_refs": []}]}}]}
        sid = packet["observations"][0]["output"]["hits"][0]["src_id"] \
            if packet["observations"] and "output" in packet["observations"][0] \
            else "SRC-001"
        return {"tool_calls": [{"name": "submit_verdict", "args": {
            "verdict": "CONFIRMED", "answer": "Пилотный бюджет Gemini — не более $1.",
            "claims": [{"claim": "Пилотный бюджет Gemini — не более $1.",
                        "provenance": "SOURCE",
                        "evidence_refs": [f"{sid}:S1"]}]}}]}

    result = AgentV6(records, model).run("Какой бюджет Gemini?")
    assert result.verdict == "CONFIRMED"
    errors = [o.get("error", "") for p in packets for o in p["observations"]]
    assert any(e.startswith("ERR_INVALID_JSON_SCHEMA") for e in errors)
