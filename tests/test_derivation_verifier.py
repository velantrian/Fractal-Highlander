"""Traceable derivation layer: confirm only with exact-line traces."""

from core.adaptive_answer import AnswerStatus
from core.derivation_verifier import verify_with_derivation


def test_arithmetic_sum_traces_to_exact_lines():
    evidence = "Alpha budget is 40 euros.\nAlpha reserve is 2 euros."
    result = verify_with_derivation(
        "The Alpha total is 42 euros.", evidence)
    assert result.status is AnswerStatus.CONFIRMED
    assert result.computed_value == "42"
    assert [line.index for line in result.source_lines] == [1, 2]
    assert all(step.source_lines for step in result.steps)


def test_arithmetic_distorted_result_abstains():
    evidence = "Alpha budget is 40 euros.\nAlpha reserve is 2 euros."
    result = verify_with_derivation(
        "The Alpha total is 43 euros.", evidence)
    assert result.status is AnswerStatus.UNKNOWN
    assert result.source_lines == ()


def test_percent_change_recomputed():
    evidence = "Revenue was 80 units.\nRevenue became 100 units."
    result = verify_with_derivation(
        "The revenue percent change is 25%.", evidence)
    assert result.status is AnswerStatus.CONFIRMED
    assert result.computed_value == "25"


def test_paraphrase_number_word_and_subject():
    evidence = "Die sechs Kernthemen der Digitalstrategie sind festgelegt."
    result = verify_with_derivation(
        "Die Digitalstrategie hat sechs Kernthemen.", evidence)
    assert result.status is AnswerStatus.CONFIRMED
    assert result.source_lines[0].text == evidence


def test_paraphrase_subject_substitution_abstains():
    evidence = "Die sechs Kernthemen der Digitalstrategie sind festgelegt."
    result = verify_with_derivation(
        "Die Verkehrsstrategie hat sechs Kernthemen.", evidence)
    assert result.status is AnswerStatus.UNKNOWN


def test_paraphrase_unit_substitution_abstains():
    evidence = "The contract lasts two years."
    result = verify_with_derivation(
        "The contract lasts two months.", evidence)
    assert result.status is AnswerStatus.UNKNOWN


def test_paraphrase_date_substitution_abstains():
    evidence = "Die Experimentierklausel gilt bis zum 31. Dezember 2026."
    result = verify_with_derivation(
        "Die Experimentierklausel gilt bis zum 31. Dezember 2027.",
        evidence)
    assert result.status is AnswerStatus.UNKNOWN


def test_identity_value_cannot_borrow_neighbouring_principle():
    evidence = ("Principle 5: Data Security\n"
                "Requirements follow.\n"
                "Principle 6: Public Interest\n"
                "The public interest prevails.")
    assert verify_with_derivation(
        "Principle 6 is Public Interest.", evidence).confirmed
    assert not verify_with_derivation(
        "Principle 6 is Data Security.", evidence).confirmed


def test_invented_claim_abstains():
    evidence = "The programme budget is EUR 20 billion."
    result = verify_with_derivation(
        "The programme guarantees EUR 999 billion to every applicant.",
        evidence)
    assert result.status is AnswerStatus.UNKNOWN


def test_incomplete_trace_abstains():
    result = verify_with_derivation(
        "The Alpha total is 42 euros.", "Alpha budget is 40 euros.")
    assert result.status is AnswerStatus.UNKNOWN
    assert result.abstain_reason


def test_every_confirmation_carries_exact_source_lines():
    evidence = "Alpha budget is 40 euros.\nAlpha reserve is 2 euros."
    result = verify_with_derivation(
        "The Alpha total is 42 euros.", evidence)
    assert result.confirmed
    exact = evidence.splitlines()
    assert all(line.text == exact[line.index - 1]
               for line in result.source_lines)


def test_numeric_pipeline_solver():
    evidence = (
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
    claim = ('- **Intermediate values:** `["110", "112"]`\n'
             '- **Policy comparison:** `{"actual_final": "112", '
             '"actual_minus_delayed": "0", '
             '"actual_relative_change_percent": "12", '
             '"delayed_round_final": "112"}`')
    result = verify_with_derivation(claim, evidence)
    assert result.confirmed, result
    distorted = claim.replace('"112"]', '"113"]', 1)
    assert not verify_with_derivation(distorted, evidence).confirmed


def test_arithmetic_does_not_confirm_one_leaf_of_compound_json():
    evidence = "Alpha budget is 40 euros.\nAlpha reserve is 2 euros."
    claim = '- **Result:** `{"total": 42, "other": 999}`'
    assert not verify_with_derivation(claim, evidence).confirmed


def test_total_sum_must_account_for_all_anchored_operands():
    evidence = ("Budget part A is 10 euros.\nBudget part B is 20 euros.\n"
                "Budget part C is 40 euros.")
    assert verify_with_derivation(
        "The total budget is 30 euros.", evidence).status.value != "confirmed"
    assert verify_with_derivation(
        "The total budget is 70 euros.", evidence).status.value == "confirmed"
