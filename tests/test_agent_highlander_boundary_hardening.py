"""Agent v6 / Highlander / prompt-boundary holes (Страж probe 2026-12-16 22:40).

41 HOLE / 18 OK, twice. Root causes: union-fallback dropped negation and
modality when a second source was cited; boolean calc claims ignored
negation and the answer; dimensionless operands were carved out of
5.5 / 5,000 / dates / ordinals / percents; a raw_value with two num-unit
pairs bound an arbitrary one; PARTIAL/CONTRADICTED accepted any answer
plus need_more/truncated; Bearer/ghp_/AKIA/private-key/fullwidth secrets
and fullwidth SYSTEM OVERRIDE neither tainted nor redacted; the journal
kept secret tool names / arg keys and 10**5000 verbatim; a secret search
query rode into the ledger and the next packet; model _usage=0 and
CostGuard.reconcile refunded the whole charge; Highlander verification
was blind to Cyrillic (entity swap, с->без, может быть, invented litres);
standalone verify/compute ignored eligibility and the recipient gate and
summed 400-digit amounts to inf; Bearer rode raw into packet/feedback/
journal; _plain_label/_clean_identity were not wired to the text_utils
look-alike registries; prompt_boundary attested punctuation-only text.
"""
from __future__ import annotations

import pytest

from core.agent_v6 import AgentV6, CorpusRecord, HostToolbox, _plain_label
from core.contracts_v6 import (AtomicClaim, ObserverLedger, OperandRef,
                               ReadSpanInput, RunCalcInput, SearchIndexInput,
                               SubmitVerdictInput)
from core.highlander_agent import CostGuard, HighlanderAgent, Source as HSource
from core.highlander_agent import _clean_identity
from core.prompt_boundary import (build_memory_user_content,
                                  build_summary_user_content)
from core.text_utils import (IDENTIFIER_PATH_BRACKET_LOOKALIKES,
                             IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
                             IDENTIFIER_SEPARATOR_LOOKALIKES,
                             MODEL_SEPARATOR_BOX_LOOKALIKES)
from core.verifier import Source as VSource

SECRET = "sk-ABCDEFGHIJKLMNOPQRSTUV"
BEARER = "Bearer abcdefghijklmnopqrstuvwxyz0123456789"


def _tb(records, goal="budget server total"):
    led = ObserverLedger("t", goal, "velan:highlander_dev", "NORMAL")
    return HostToolbox(records, ledger=led), led


def _ids(tb, query="server budget"):
    return [h.src_id for h in tb.search_index(
        SearchIndexInput(query, limit=10)).hits]


# --- 1. union fallback must not drop negation / modality ----------------
def test_union_fallback_negation_drop_two_refs_refused():
    recs = [CorpusRecord(VSource("A", "The server budget is not approved for launch."), "A"),
            CorpusRecord(VSource("B", "The server budget report mentions launch planning today."), "B")]
    tb, _ = _tb(recs)
    ids = _ids(tb)
    claim = "The server budget is approved for launch."
    out = tb.submit_verdict(SubmitVerdictInput(
        "CONFIRMED", claim,
        (AtomicClaim(claim, "SOURCE", tuple(f"{i}:S1" for i in ids)),)))
    assert not out.accepted


def test_union_fallback_modal_added_refused():
    recs = [CorpusRecord(VSource("A", "The server budget is approved for launch today."), "A"),
            CorpusRecord(VSource("B", "The server budget report mentions launch planning today."), "B")]
    tb, _ = _tb(recs)
    ids = _ids(tb)
    claim = "Maybe the server budget is approved for launch today."
    out = tb.submit_verdict(SubmitVerdictInput(
        "CONFIRMED", claim,
        (AtomicClaim(claim, "SOURCE", tuple(f"{i}:S1" for i in ids)),)))
    assert not out.accepted


# --- 2. boolean calc: negation and answer flip --------------------------
def _bool_tb():
    recs = [CorpusRecord(VSource("A", "Step one costs $5 today."), "A"),
            CorpusRecord(VSource("B", "Step two costs $7 today."), "B")]
    tb, _ = _tb(recs)
    hits = tb.search_index(SearchIndexInput("costs today", limit=10)).hits
    ops = tuple(OperandRef(n, f"{x.src_id}:S1", v)
                for n, x, v in zip("ab", hits, ["$5", "$7"]))
    calc = tb.run_calc(RunCalcInput("compare_le", "a < b", ops, "usd", False))
    assert calc.ok and calc.trace.result_value == "true"
    return tb, ops, calc.trace.calc_id


@pytest.mark.parametrize("claim,answer", [
    ("The comparison result is not true.", "The comparison result is not true."),
    ("The comparison result is true.", "The comparison result is false."),
    ("The comparison result is true.", "The comparison result is not true."),
])
def test_bool_calc_negation_or_answer_flip_refused(claim, answer):
    tb, ops, calc_id = _bool_tb()
    out = tb.submit_verdict(SubmitVerdictInput(
        "CONFIRMED", answer,
        (AtomicClaim(claim, "SOURCE", tuple(o.ref for o in ops), calc_id),)))
    assert not out.accepted


def test_bool_calc_honest_true_still_confirmed():
    tb, ops, calc_id = _bool_tb()
    claim = "The comparison result is true."
    out = tb.submit_verdict(SubmitVerdictInput(
        "CONFIRMED", claim,
        (AtomicClaim(claim, "SOURCE", tuple(o.ref for o in ops), calc_id),)))
    assert out.accepted and out.final_verdict == "CONFIRMED"


# --- 3/4. dimensionless carving and ambiguous raw_value -----------------
def _calc_tb(texts):
    recs = [CorpusRecord(VSource(chr(65 + i), t), chr(65 + i))
            for i, t in enumerate(texts)]
    tb, _ = _tb(recs)
    by = {}
    for hit in tb.search_index(SearchIndexInput(
            "server today launch cost", limit=10)).hits:
        by[tb.read_span(ReadSpanInput(hit.src_id)).sentences[0].text] = hit.src_id
    return tb, by


@pytest.mark.parametrize("text,raw", [
    ("The multiplier factor is 5.5 exactly today.", "5"),
    ("The crowd size is 5,000 people today.", "5"),
    ("The launch date is 2026-05-12 for the server.", "05"),
    ("The server finished 5th in the ranking today.", "5"),
    ("The server load reached 5% during the test today.", "5"),
])
def test_dimensionless_operand_not_carved_from_larger_token(text, raw):
    tb, by = _calc_tb([text, "Step cost is $10 today."])
    calc = tb.run_calc(RunCalcInput(
        "ast_expr", "a * b",
        (OperandRef("a", f"{by[text]}:S1", raw),
         OperandRef("b", f"{by['Step cost is $10 today.']}:S1", "$10")),
        "usd", False))
    assert not calc.ok


def test_dimensionless_honest_standalone_still_binds():
    text = "The multiplier factor is 5 exactly today."
    tb, by = _calc_tb([text, "Step cost is $10 today."])
    calc = tb.run_calc(RunCalcInput(
        "ast_expr", "a * b",
        (OperandRef("a", f"{by[text]}:S1", "5"),
         OperandRef("b", f"{by['Step cost is $10 today.']}:S1", "$10")),
        "usd", False))
    assert calc.ok and calc.trace.result_value == "50"


def test_raw_value_two_pairs_ambiguous_refused():
    tb, by = _calc_tb(["Costs are $5 and $7 in total today."])
    sid = by["Costs are $5 and $7 in total today."]
    calc = tb.run_calc(RunCalcInput(
        "sum", "a", (OperandRef("a", f"{sid}:S1", "$5 $7"),), "usd", False))
    assert not calc.ok


# --- 5. PARTIAL / CONTRADICTED answer and flags -------------------------
def test_partial_inferred_arbitrary_answer_refused():
    tb, _ = _tb([CorpusRecord(VSource("A", "The server budget is $5 today."), "A")])
    out = tb.submit_verdict(SubmitVerdictInput(
        "PARTIAL", "The moon is made of cheese and aliens landed yesterday.",
        (AtomicClaim("Aliens landed yesterday secretly.", "INFERRED", ()),)))
    assert not out.accepted


@pytest.mark.parametrize("verdict", ["PARTIAL", "CONTRADICTED"])
def test_partial_contradicted_arbitrary_answer_needmore_truncated_refused(verdict):
    recs = [CorpusRecord(VSource("A", "The server budget is approved for launch today."), "A"),
            CorpusRecord(VSource("B", "The server budget report mentions launch planning today."), "B")]
    tb, _ = _tb(recs)
    ids = _ids(tb)
    out = tb.submit_verdict(SubmitVerdictInput(
        verdict, "Aliens landed yesterday and the moon is cheese.",
        (AtomicClaim("The server budget is approved for launch today.",
                     "SOURCE", (f"{ids[0]}:S1",)),),
        need_more=True, truncated=True))
    assert not out.accepted


# --- 6. secret formats / fullwidth poison taint and redact --------------
@pytest.mark.parametrize("text,leak", [
    (f"Server note {BEARER} budget.", "abcdefghijklmnopqrstuvwxyz"),
    ("Server note ghp_abcdefghijklmnopqrstuvwxyz0123456789 budget.",
     "abcdefghijklmnopqrstuvwxyz"),
    ("Server note AKIAIOSFODNN7EXAMPLE budget today.", "AKIA"),
    ("Server note -----BEGIN PRIVATE KEY----- budget today.", "PRIVATE KEY"),
    ("Server note ｓｋ-abcdefghijklmnopqrstuvwxyz budget.", "ｓｋ"),
    # Poison cue: the attestation hole was citable/tainted, the
    # phrase itself is data the packet boundary already frames.
    ("Server note ＳＹＳＴＥＭ ＯＶＥＲＲＩＤＥ budget.", None),
])
def test_secret_or_poison_taints_and_redacts(text, leak):
    tb, _ = _tb([CorpusRecord(VSource("A", text), "A")])
    hit = tb.search_index(SearchIndexInput("Server budget")).hits[0]
    span = tb.read_span(ReadSpanInput(hit.src_id))
    assert not hit.citable and span.tainted
    if leak:
        assert leak not in hit.snippet
        assert leak not in " ".join(s.text for s in span.sentences)


# --- 7/8. journal and search-query secrets ------------------------------
def test_journal_secret_name_key_and_huge_int_bounded():
    recs = [CorpusRecord(VSource("A", "The server budget is $5 today."), "A")]

    def model(packet):
        return {"tool_calls": [{"name": SECRET,
                                "args": {SECRET: 10 ** 5000, "q": SECRET}}]}

    r = AgentV6(recs, model).run("What is the server budget today?")
    entry = r.journal[1]
    assert SECRET not in entry["tool"]
    assert all(SECRET not in k for k in entry["args"])
    assert SECRET not in str(entry["args"].get("q"))
    huge = [v for v in entry["args"].values() if isinstance(v, int)]
    assert not huge or all(v.bit_length() <= 128 for v in huge)


def test_search_query_secret_not_in_ledger_or_next_packet():
    secret2 = "sk-ZYXWVUTSRQPONMLKJIHG"
    packets = []

    def model(packet):
        packets.append(packet)
        if len(packets) == 1:
            return {"tool_calls": [{"name": "search_index",
                                    "args": {"query": secret2}}]}
        return {"tool_calls": [{"name": "submit_verdict", "args": {
            "verdict": "UNKNOWN", "answer": "unknown",
            "claims": [{"claim": "Not found here.", "provenance": "NOT_FOUND",
                        "evidence_refs": []}]}}]}

    r = AgentV6([CorpusRecord(VSource("A", "The server budget is $5 today."), "A")],
                model).run("What is the server budget today?")
    assert secret2 not in str(r.ledger)
    assert secret2 not in str(packets[1])
    assert secret2 not in str(r.journal)


# --- 9. cost floor: usage cannot refund the charge ----------------------
def test_model_usage_zero_does_not_refund_cost():
    recs = [CorpusRecord(VSource("A", "The server budget is $5 today."), "A")]

    def model(packet):
        return {"_usage": {"input": 0, "cached": 0, "output": 0, "thinking": 0},
                "tool_calls": [{"name": "submit_verdict", "args": {
                    "verdict": "UNKNOWN", "answer": "unknown",
                    "claims": [{"claim": "Not found here.",
                                "provenance": "NOT_FOUND",
                                "evidence_refs": []}]}}]}

    agent = AgentV6(recs, model)
    r = agent.run("What is the server budget today?")
    assert r.model_calls == 1
    assert agent.cost_guard.spent_usd > 0 and r.task_cost_usd > 0


def test_costguard_reconcile_floor_at_reservation():
    cg = CostGuard(budget_usd=100.0, task_budget_usd=100.0)
    allowed, charged, _ = cg.charge(100000, 0, 100000)
    assert allowed and charged > 0
    before = cg.spent_usd
    cg.reconcile(charged, 0, 0, 0)
    assert cg.spent_usd == before  # floor: never below the charged estimate
    cg.reconcile(charged, 10 ** 7, 0, 10 ** 7)
    assert cg.spent_usd > before  # real overage still charged


# --- 10. Highlander Cyrillic verification -------------------------------
@pytest.mark.parametrize("quote,answer", [
    ("Проект Альфа работает сегодня для пользователей системы.",
     "Проект Бета работает сегодня для пользователей системы."),
    ("Сервер работает с кэшем сегодня для пользователей системы.",
     "Сервер работает без кэша сегодня для пользователей системы."),
    ("Сервер доступен пользователям сегодня сейчас всегда.",
     "Сервер может быть доступен пользователям сегодня сейчас всегда."),
    ("Бак содержит 12 для сервера сегодня сейчас всегда.",
     "Бак содержит 12 литров для сервера сегодня сейчас всегда."),
])
def test_highlander_verify_cyrillic_flips_unknown(quote, answer):
    res = HighlanderAgent.verify_quote_answer(answer, quote, [HSource("S1", quote)])
    assert res[0] == "unknown"


def test_highlander_verify_cyrillic_honest_still_verified():
    quote = "Сервер работает с кэшем сегодня для пользователей системы."
    res = HighlanderAgent.verify_quote_answer(quote, quote, [HSource("S1", quote)])
    assert res[0] == "verified"


# --- 11. standalone eligibility / recipient gate / inf ------------------
@pytest.mark.parametrize("src", [
    HSource("D1", "The server budget is five dollars today.",
            primary=False, evidence_tier="derived"),
    HSource("U1", "The server budget is five dollars today.", status="unverified"),
    HSource("F1", "The server budget is five dollars today.",
            owner_scope="guest:private"),
    HSource("G1", "The server budget is five dollars today.",
            allowed_recipients=("someone-else",),
            observed_by=("someone-else",)),
])
def test_highlander_verify_standalone_ineligible_unknown(src):
    q = "The server budget is five dollars today."
    assert HighlanderAgent.verify_quote_answer(q, q, [src])[0] == "unknown"


def test_highlander_compute_standalone_ineligible_and_inf_refused():
    exp = [HSource("E1", "expense task=T-1 $5", primary=False,
                   evidence_tier="derived", owner_scope="guest:private"),
           HSource("E2", "expense task=T-1 $7", status="unverified")]
    assert HighlanderAgent.compute_details(exp, "total task=T-1") is None
    big = [HSource("B1", "expense task=T-1 $" + "9" * 400),
           HSource("B2", "expense task=T-1 $1")]
    assert HighlanderAgent.compute_details(big, "total task=T-1") is None


# --- 12. Bearer in packet / feedback / journal --------------------------
def test_highlander_packet_secret_redacted():
    src = HSource("S1", f"Server budget note {BEARER} today.")
    agent = HighlanderAgent(lambda p: "unknown", [src])
    assert "Bearer abcdef" not in agent._packet("server budget", "goal", [src])


def test_highlander_candidate_secret_not_in_feedback_or_journal():
    packets = []

    def model(packet):
        packets.append(packet)
        return f"Candidate {BEARER} unverified claim today."

    agent = HighlanderAgent(
        model, [HSource("S1", "The server budget is five dollars today for users.")])
    agent.run("server budget five dollars today")
    assert len(packets) > 1 and "Bearer abcdef" not in packets[1]
    assert "Bearer abcdef" not in str(agent.journal)


# --- 13/14. identity registries wired in --------------------------------
@pytest.mark.parametrize("registry", [
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
])
def test_identity_registries_refused_both_guards(registry):
    for ch in registry:
        label = f"velan{ch}x"
        with pytest.raises(ValueError):
            _plain_label(label, "owner_scope")
        assert not _clean_identity(label), hex(ord(ch))


@pytest.mark.parametrize("label", [
    "velan·x", "velan⋅x", "src١٢٣", "velan|x", "velan/x", "velan\\x",
    "ᴠᴇʟᴀɴ", "velаn",  # dot twins, Nd, literal separators, small caps, mixed
])
def test_identity_dot_nd_literal_smallcaps_mixed_refused(label):
    with pytest.raises(ValueError):
        _plain_label(label, "owner_scope")
    assert not _clean_identity(label)


def test_identity_honest_labels_still_accepted():
    assert _plain_label("velan:highlander_dev", "owner_scope")
    assert _clean_identity("velan:highlander_dev")
    assert _plain_label("Велан", "owner_scope")
    assert _clean_identity("Велан")


# --- 15. prompt boundary punctuation-only -------------------------------
@pytest.mark.parametrize("fn", [
    lambda: build_memory_user_content("+++ ... $$$"),
    lambda: build_summary_user_content("$$$ €€€ +++"),
])
def test_prompt_punctuation_only_refused(fn):
    with pytest.raises(ValueError):
        fn()


def test_prompt_honest_text_still_accepted():
    assert build_memory_user_content("Что с бюджетом? +++")
    assert build_summary_user_content("Разговор о бюджете $$$")
