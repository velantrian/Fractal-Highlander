"""Total-guard honesty: the model must not disable completeness.

run_calc used to hardcode total_guard_checked=True even when the model
passed require_all_doc_lines=False, so a subset sum attested a false
CONFIRMED total. The host now recomputes missing siblings itself.
"""
from core.agent_v6 import CorpusRecord, HostToolbox
from core.contracts_v6 import (
    AtomicClaim, CalcTrace, ObserverLedger, OperandRef, RunCalcInput,
    SearchIndexInput, SubmitVerdictInput,
)
from core.verifier import Source


def _toolbox(goal="total cost usd steps"):
    recs = [
        CorpusRecord(Source("LOG-1", "[task=T-104 budget_limit=$0.02] Step 1 cost $0.004."), "LOG"),
        CorpusRecord(Source("LOG-2", "[task=T-104] Step 2 cost $0.008."), "LOG"),
        CorpusRecord(Source("LOG-3", "[task=T-104] Step 3 cost $0.003."), "LOG"),
    ]
    ledger = ObserverLedger("t", goal, "velan:highlander_dev", "NORMAL")
    tb = HostToolbox(recs, ledger=ledger)
    hits = tb.search_index(SearchIndexInput("T-104 cost", limit=10)).hits
    ids = [h.src_id for h in hits if "Step" in h.snippet]
    assert len(ids) == 3
    ops = tuple(OperandRef(n, f"{i}:S1", v)
                for n, i, v in zip("abc", ids, ["$0.004", "$0.008", "$0.003"]))
    return tb, ledger, ids, ops


def _submit(tb, text, ids, calc_id):
    claim = AtomicClaim(text, "SOURCE", tuple(f"{i}:S1" for i in ids), calc_id)
    return tb.submit_verdict(SubmitVerdictInput("CONFIRMED", text, (claim,)))


def test_subset_calc_trace_is_honest_about_unchecked_guard():
    tb, _ledger, ids, ops = _toolbox()
    out = tb.run_calc(RunCalcInput("sum", "a+b", ops[:2], "usd", False))
    assert out.ok and out.trace.result_value == "0.012"
    assert out.trace.total_guard_checked is False
    assert out.trace.missing_sibling_refs == (f"{ids[2]}:S1",)


def test_subset_sum_cannot_confirm_total():
    tb, _ledger, ids, ops = _toolbox()
    out = tb.run_calc(RunCalcInput("sum", "a+b", ops[:2], "usd", False))
    res = _submit(tb, "Total cost is $0.012.", ids[:2], out.trace.calc_id)
    assert not res.accepted
    assert res.feedback.error_code == "ERR_CALC_MISSING_OPERANDS"


def test_goal_total_blocks_subset_even_without_total_word_in_claim():
    tb, _ledger, ids, ops = _toolbox(goal="How much did all steps cost in usd?")
    out = tb.run_calc(RunCalcInput("sum", "a+b", ops[:2], "usd", False))
    res = _submit(tb, "Cost is $0.012.", ids[:2], out.trace.calc_id)
    assert not res.accepted


def test_russian_total_word_blocks_subset():
    tb, _ledger, ids, ops = _toolbox(goal="расход шагов usd")
    out = tb.run_calc(RunCalcInput("sum", "a+b", ops[:2], "usd", False))
    res = _submit(tb, "Итого расход $0.012.", ids[:2], out.trace.calc_id)
    assert not res.accepted


def test_partial_claim_still_confirms():
    tb, _ledger, ids, ops = _toolbox(goal="cost of steps 1 and 2 usd")
    out = tb.run_calc(RunCalcInput("sum", "a+b", ops[:2], "usd", False))
    res = _submit(tb, "Steps 1 and 2 cost $0.012.", ids[:2], out.trace.calc_id)
    assert res.accepted


def test_complete_calc_confirms_total_even_if_model_skipped_guard():
    # Completeness is a host-recomputed fact, not the model's flag.
    tb, _ledger, ids, ops = _toolbox()
    out = tb.run_calc(RunCalcInput("sum", "a+b+c", ops, "usd", False))
    assert out.ok and out.trace.missing_sibling_refs == ()
    res = _submit(tb, "Total cost is $0.015.", ids, out.trace.calc_id)
    assert res.accepted


def test_forged_checked_trace_with_missing_sibling_rejected():
    tb, ledger, ids, ops = _toolbox()
    forged = CalcTrace(
        "CALC-99", "a+b",
        (("a", f"{ids[0]}:S1", "0.004", "usd"),
         ("b", f"{ids[1]}:S1", "0.008", "usd")),
        "0.012", "usd", True, ())
    ledger.calc_traces.append(forged)
    res = _submit(tb, "Total cost is $0.012.", ids[:2], "CALC-99")
    assert not res.accepted


def test_auto_matched_subset_cannot_confirm_total():
    tb, _ledger, ids, ops = _toolbox()
    out = tb.run_calc(RunCalcInput("sum", "a+b", ops[:2], "usd", False))
    assert out.ok
    res = _submit(tb, "Total cost is $0.012.", ids[:2], None)
    assert not res.accepted
