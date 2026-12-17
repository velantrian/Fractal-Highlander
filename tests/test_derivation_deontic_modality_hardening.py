"""Deontic-verb anchors, operand dedupe punctuation, symmetric modality.

Guard probe 2026-12-16:
1. The same operand line with different edge punctuation ("...euros."
   vs "...euros!") counted as two operands and recomputed 40+40=80.
2. ``prohibits``/``defines`` sat in ``_GENERIC``, so a prohibition
   claim confirmed on definition evidence (anchored paraphrase).
3. ``verify_quote_answer`` checked dropped modality only: an answer
   adding "will"/"planned" to a plain source still CONFIRMED.
"""
from core.derivation_verifier import verify_with_derivation as V
from core.verifier import HighlanderVerifier, Source


# ------------------------------------------------- 1. operand dedupe
def test_duplicate_operand_edge_punctuation_not_double_counted():
    for twin in (
        "Alpha budget is 40 euros!",
        "Alpha budget is 40 euros...",
        "'Alpha budget is 40 euros'",
        '"Alpha budget is 40 euros"',
        "(Alpha budget is 40 euros)",
        "Alpha budget is 40 euros?",
    ):
        result = V("Alpha total is 80 euros",
                   ["Alpha budget is 40 euros.", twin])
        assert not result.confirmed, twin


def test_duplicate_operand_apostrophe_variant_not_double_counted():
    result = V("Alpha total is 80 euros",
               ["Alpha's budget is 40 euros.",
                "Alpha’s budget is 40 euros!"])
    assert not result.confirmed


def test_honest_distinct_operands_still_confirm():
    # Different facts, same number: not duplicates.
    result = V("Alpha total is 80 euros",
               ["Alpha budget is 40 euros.",
                "Alpha reserve is 40 euros."])
    assert result.confirmed
    # Different numbers stay different operands.
    result = V("Alpha total is 81 euros",
               ["Alpha budget is 40 euros.",
                "Alpha reserve is 41 euros!"])
    assert result.confirmed


# ------------------------------------------- 2. deontic/generic verbs
def test_prohibits_not_confirmed_on_defines_evidence():
    assert not V("Alpha prohibits Beta 100",
                 ["Alpha defines Beta 100"]).confirmed
    assert not V("Alpha defines Beta 100",
                 ["Alpha prohibits Beta 100"]).confirmed


def test_meaning_verbs_not_interchangeable_generic():
    for claim in (
        "Alpha allocates Beta 100",
        "Alpha targets Beta 100",
        "Alpha connects Beta 100",
        "Alpha darf Beta 100",
    ):
        assert not V(claim, ["Alpha defines Beta 100"]).confirmed, claim


def test_same_meaning_verb_still_confirms():
    assert V("Alpha prohibits Beta 100",
             ["Alpha prohibits Beta 100"]).confirmed
    assert V("Alpha defines Beta 100",
             ["Alpha defines Beta 100"]).confirmed
    # Inflection of the same verb anchors via stem matching.
    assert V("Alpha prohibits Beta 100",
             ["Beta 100 is prohibited by Alpha"]).confirmed


# ------------------------------------------------ 3. symmetric modality
def _verify(answer, quote):
    return HighlanderVerifier().verify_quote_answer(
        answer, quote, [Source("s1", quote)])


def test_added_modality_not_attested():
    for answer in (
        "Alpha will be the owner.",
        "Alpha is the planned owner.",
        "Alpha might be the owner.",
        "Alpha would be the owner.",
        "Alpha should be the owner.",
        "Alpha is expected to be the owner.",
    ):
        result = _verify(answer, "Alpha is the owner.")
        assert result.status == "UNKNOWN", answer
        assert result.reason == "ERR_MODALITY_HALLUCINATED", answer


def test_swapped_modality_not_attested():
    result = _verify("Alpha is the planned owner.",
                     "Alpha might be the owner.")
    assert result.status == "UNKNOWN"
    assert result.reason == "ERR_MODALITY_HALLUCINATED"


def test_same_modality_both_sides_confirms():
    assert _verify("Alpha is the planned owner.",
                   "Alpha is the planned owner.").status == "CONFIRMED"
    assert _verify("Alpha will be the owner.",
                   "Alpha will be the owner.").status == "CONFIRMED"
    # Same modality family, different inflection.
    assert _verify("Alpha is planning the release.",
                   "Alpha planned the release.").status == "CONFIRMED"


def test_dropped_modality_unchanged():
    result = _verify("Alpha is the owner.",
                     "Alpha is the planned owner.")
    assert result.status == "UNKNOWN"
    assert result.reason == "ERR_MODALITY_DROPPED"
    assert _verify("Alpha is the owner.",
                   "Alpha is the owner.").status == "CONFIRMED"
