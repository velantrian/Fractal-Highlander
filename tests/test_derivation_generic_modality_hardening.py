"""Generic-word anchors, indicative qualifier, modal symmetry.

Guard probe 2026-12-16:
1. ``funding``/``dated``/``indicative`` sat in ``_GENERIC``, so a
   funding claim confirmed on budget evidence and indicative swapped
   freely with definitive/plain in derivation, literal and quote
   layers; indicative operands recomputed as exact.
2. ``verify_quote_answer`` modality vocabulary lacked may/must/
   plans/set to, and the dropped check only fired when *every*
   modality vanished -- narrowing a double modality confirmed.
3. The derivation plan vocabulary lacked expected/intends/scheduled/
   plans, and will/planned shared one label, so plan evidence
   strengthened into a will claim.
"""
from core.answer_verifier import verify_against_evidence
from core.derivation_verifier import verify_with_derivation as V
from core.verifier import HighlanderVerifier, Source


def _quote(answer, quote):
    return HighlanderVerifier().verify_quote_answer(
        answer, quote, [Source("s1", quote)])


def _literal_confirmed(claim, evidence):
    try:
        status, _snippets, _ = verify_against_evidence(claim, evidence)
    except ValueError:
        return False
    return status.value == "confirmed"


# --------------------------------------- 1. funding/dated are content
def test_funding_not_confirmed_on_other_attribute():
    for claim, evidence in (
        ("Alpha funding is 100 euros", "Alpha budget is 100 euros"),
        ("Alpha budget is 100 euros", "Alpha funding is 100 euros"),
        ("Alpha funding is 100 euros", "Alpha revenue is 100 euros"),
        ("Alpha funding is 100 euros", "Alpha is 100 euros"),
        ("Alpha is 100 euros", "Alpha funding is 100 euros"),
    ):
        assert not V(claim, [evidence]).confirmed, (claim, evidence)
        assert _quote(claim, evidence).status == "UNKNOWN", (
            claim, evidence)


def test_dated_not_interchangeable_with_funding():
    for claim, evidence in (
        ("Alpha dated 100", "Alpha funding 100"),
        ("Alpha funding 100", "Alpha dated 100"),
        ("Alpha is dated 2026", "Alpha is funded 2026"),
        ("Alpha report is dated 2026", "Alpha report is funding 2026"),
        ("Alpha dated budget is 100 euros",
         "Alpha current budget is 100 euros"),
        ("Alpha budget is 100 euros", "Alpha dated budget is 100 euros"),
    ):
        assert not V(claim, [evidence]).confirmed, (claim, evidence)
        assert _quote(claim, evidence).status == "UNKNOWN", (
            claim, evidence)


def test_same_funding_dated_word_still_confirms():
    for text in (
        "Alpha funding is 100 euros",
        "Alpha report is dated 2026",
        "Alpha budget is 100 euros",
    ):
        assert V(text, [text]).confirmed, text
        assert _quote(text, text).status == "CONFIRMED", text
    # A funding line is still an exact arithmetic operand.
    assert V("Alpha total is 80 euros",
             ["Alpha funding is 40 euros",
              "Alpha reserve is 40 euros"]).confirmed


# ------------------------------------------ 2. indicative qualifier
def test_indicative_not_swapped_with_definitive_or_plain():
    for claim, evidence in (
        ("Alpha price is indicative 100 euros",
         "Alpha price is definitive 100 euros"),
        ("Alpha price is definitive 100 euros",
         "Alpha price is indicative 100 euros"),
        ("Alpha budget is 100 euros",
         "Alpha indicative budget is 100 euros"),
        ("Alpha indicative budget is 100 euros",
         "Alpha budget is 100 euros"),
        ("Alpha indicative budget is 100 euros",
         "Alpha final budget is 100 euros"),
        ("Alpha final budget is 100 euros",
         "Alpha indicative budget is 100 euros"),
    ):
        assert not V(claim, [evidence]).confirmed, (claim, evidence)
        assert not _literal_confirmed(claim, evidence), (claim, evidence)
        assert _quote(claim, evidence).status == "UNKNOWN", (
            claim, evidence)


def test_indicative_operands_do_not_recompute_exact_total():
    result = V("Alpha total is 80 euros",
               ["Alpha indicative budget is 40 euros",
                "Alpha indicative reserve is 40 euros"])
    assert not result.confirmed


def test_same_indicative_word_still_confirms():
    text = "Alpha indicative budget is 100 euros"
    assert V(text, [text]).confirmed
    assert _literal_confirmed(text, text)
    assert _quote(text, text).status == "CONFIRMED"
    # Definitive operands stay exact.
    assert V("Alpha total is 80 euros",
             ["Alpha definitive budget is 40 euros",
              "Alpha definitive reserve is 40 euros"]).confirmed


# ------------------------------------- 3. quote modality vocabulary
def test_quote_plain_claim_on_may_must_plans_set_to():
    for evidence in (
        "Alpha may be the owner.",
        "Alpha must be the owner.",
        "Alpha plans to be the owner.",
        "Alpha is set to be the owner.",
    ):
        result = _quote("Alpha is the owner.", evidence)
        assert result.status == "UNKNOWN", evidence
        assert result.reason == "ERR_MODALITY_DROPPED", evidence


def test_quote_added_may_must_plans_set_to_not_attested():
    for answer in (
        "Alpha may be the owner.",
        "Alpha must be the owner.",
        "Alpha plans to be the owner.",
        "Alpha is set to be the owner.",
    ):
        result = _quote(answer, "Alpha is the owner.")
        assert result.status == "UNKNOWN", answer
        # "may" is also a direction pole, which fires first.
        assert result.reason in (
            "ERR_MODALITY_HALLUCINATED", "ERR_DIRECTION_MISMATCH"), answer


def test_quote_modality_narrowing_not_attested():
    # Dropping one of two modalities is still dropping modality.
    for answer, quote in (
        ("Alpha is the planned owner.", "Alpha may be the planned owner."),
        ("Alpha will be the owner.", "Alpha will possibly be the owner."),
        ("Alpha may be the owner.", "Alpha may be the planned owner."),
        ("Alpha will possibly be the owner.", "Alpha will be the owner."),
    ):
        result = _quote(answer, quote)
        assert result.status == "UNKNOWN", (answer, quote)


def test_quote_same_modality_still_confirms():
    for text in (
        "Alpha may be the owner.",
        "Alpha must be the owner.",
        "Alpha plans to be the owner.",
        "Alpha is set to be the owner.",
        "Alpha may be the planned owner.",
        "Alpha will possibly be the owner.",
        "Alpha will be the owner.",
        "Alpha is the planned owner.",
        "Alpha is the owner.",
    ):
        assert _quote(text, text).status == "CONFIRMED", text


# --------------------------------- 4. derivation plan/future split
def test_derivation_plain_claim_on_plan_evidence():
    for evidence in (
        "Alpha is expected to be the owner.",
        "Alpha intends to be the owner.",
        "Alpha is scheduled to be the owner.",
        "Alpha plans to be the owner.",
        "Alpha is set to be the owner.",
        "Alpha is the planned owner.",
        "Alpha will be the owner.",
    ):
        assert not V("Alpha is the owner.", [evidence]).confirmed, evidence


def test_derivation_plan_not_strengthened_to_will():
    assert not V("Alpha will be the owner.",
                 ["Alpha is the planned owner."]).confirmed
    assert not V("Alpha is the planned owner.",
                 ["Alpha will be the owner."]).confirmed
    # Same split with numbers (literal layer must not inherit it).
    assert not V("Alpha budget will be 100 euros",
                 ["Alpha planned budget is 100 euros"]).confirmed
    assert not V("Alpha planned budget is 100 euros",
                 ["Alpha budget will be 100 euros"]).confirmed


def test_derivation_same_plan_future_still_confirms():
    for text in (
        "Alpha is expected to be the owner.",
        "Alpha intends to be the owner.",
        "Alpha is scheduled to be the owner.",
        "Alpha plans to be the owner.",
        "Alpha is the planned owner.",
        "Alpha will be the owner.",
        "Alpha budget will be 100 euros",
        "Alpha planned budget is 100 euros",
    ):
        assert V(text, [text]).confirmed, text
