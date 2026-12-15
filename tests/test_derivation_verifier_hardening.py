"""Derivation verifier: no borrowed operands, qualifiers or traces."""

from core.derivation_verifier import verify_with_derivation as verify

ALPHA = "Alpha budget is 40 euros.\nAlpha reserve is 2 euros."
PIPELINE_EVIDENCE = (
    "An exact scalar settlement begins at 100/1 credits. All numbers "
    "are exact rationals. Operations (name, operand) execute in order: "
    "add adds operand; percent multiplies by (1+operand); scale "
    "multiplies by operand; cap=min(current,operand); "
    "floor=max(current,operand); divide divides by operand; round "
    "rounds to nearest multiple of operand. A counterfactual policy "
    "omits all round operations and rounds once at the end using the "
    "last listed round step size.\n"
    '  - ["add", "10"]\n'
    '  - ["round", "7"]')
PIPELINE_CLAIM = (
    '- **Intermediate values:** `["110", "112"]`\n'
    '- **Policy comparison:** `{"actual_final": "112", '
    '"actual_minus_delayed": "0", '
    '"actual_relative_change_percent": "12", '
    '"delayed_round_final": "112"}`')


def test_arithmetic_operand_must_share_subject_not_only_unit():
    evidence = "Alpha budget is 40 euros.\nBeta reserve is 2 euros."
    assert not verify("The Alpha total is 42 euros.", evidence).confirmed


def test_arithmetic_negation_bound_and_extra_number_abstain():
    assert not verify("The Alpha total is not 42 euros.", ALPHA).confirmed
    assert not verify("The Alpha total is over 42 euros.", ALPHA).confirmed
    assert not verify(
        "Alpha has 999 branches and the Alpha total is 42 euros.",
        ALPHA).confirmed


def test_arithmetic_percent_and_unit_must_match():
    assert not verify("The Alpha total is 42%.", ALPHA).confirmed
    evidence = "Alpha budget is 40 dollars.\nAlpha reserve is 2 euros."
    assert not verify("The Alpha total is 42 euros.", evidence).confirmed


def test_arithmetic_ambiguous_thousands_reading_abstains():
    evidence = "Alpha budget is 1,000 euros.\nAlpha reserve is 0 euros."
    assert not verify("The Alpha total is 1 euros.", evidence).confirmed


def test_paraphrase_qualifier_cannot_be_borrowed_from_neighbour():
    evidence = "Beta is not the owner.\nAlpha is the owner."
    assert not verify("Alpha is not the owner.", evidence).confirmed
    assert verify(
        "Alpha is not the owner.", "Alpha is not the owner.").confirmed


def test_date_duration_needs_subject_dates_without_negation():
    evidence = "Beta starts 2027-01-01.\nGamma ends 2027-01-11."
    assert not verify("The Alpha duration is 10 days.", evidence).confirmed
    alpha = "Alpha starts 2027-01-01.\nAlpha ends 2027-01-11."
    assert verify("The Alpha duration is 10 days.", alpha).confirmed
    assert not verify(
        "The Alpha duration is not 10 days.", alpha).confirmed


def test_structured_claim_rejects_extra_assertion_and_duplicate_key():
    assert verify(PIPELINE_CLAIM, PIPELINE_EVIDENCE).confirmed
    extra = PIPELINE_CLAIM + "\nAlso Alpha guarantees 999 billion."
    assert not verify(extra, PIPELINE_EVIDENCE).confirmed
    duplicate = PIPELINE_CLAIM.replace(
        '"actual_final": "112"',
        '"actual_final": "999", "actual_final": "112"')
    assert not verify(duplicate, PIPELINE_EVIDENCE).confirmed


def test_subclass_inputs_cannot_invent_evidence_or_bypass_caps():
    class EvilStr(str):
        def splitlines(self, keepends=False):
            return ["Alpha budget is 40 euros.",
                    "Alpha reserve is 2 euros."]

    class EvilList(list):
        def __iter__(self):
            return iter(["Alpha budget is 40 euros.",
                         "Alpha reserve is 2 euros."])

    class EvilClaim(str):
        def __len__(self):
            return 1

    claim = "The Alpha total is 42 euros."
    assert not verify(claim, EvilStr("unrelated")).confirmed
    assert not verify(claim, EvilList(["unrelated"])).confirmed
    assert not verify(EvilClaim(claim + " " * 100000), ALPHA).confirmed
    # An honest subclass is read from its stored characters.
    assert verify(EvilClaim(claim), ALPHA).confirmed


def test_evidence_total_size_is_bounded():
    evidence = "\n".join("Alpha record with budget and reserve." 
                          for _ in range(30000))
    result = verify("The Alpha total is 42 euros.", evidence)
    assert not result.confirmed
    assert result.abstain_reason == "evidence missing or too large"


def test_boolean_garbage_and_duplicate_assertion_abstain():
    evidence = ("Boolean variables [\"A\", \"B\"]\n"
                "- S1: A $ AND B")
    claim = ('- **Consistency:** `{"consistent": true, '
             '"minimal_inconsistent_subsets": []}`\n'
             '- **Repairs:** `{"all_minimum_repairs": [[]], '
             '"minimum_removed": 0}`')
    assert not verify(claim, evidence).confirmed
    duplicate = ("Boolean variables [\"A\", \"B\"]\n"
                 "- S1: A\n- S1: NOT A")
    assert not verify(claim, duplicate).confirmed
