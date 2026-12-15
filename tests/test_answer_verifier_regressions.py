import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence


@pytest.mark.parametrize(
    "evidence",
    [
        "Nora wrote “release ready”. Mira wrote another note.",
        "Miran wrote “release ready”. Mira wrote another note.",
        "Mira previously wrote “release ready”.",
        "Maybe Mira wrote “release ready”.",
        "Did Mira write “release ready”?",
        "Mira did not write “release ready”.",
        "Mira did not write “do not ship”.",
    ],
)
def test_quote_requires_matching_attribution_and_status(evidence):
    quote = "do not ship" if "do not ship" in evidence else "release ready"
    with pytest.raises(ValueError, match="unsupported exact claim"):
        verify_against_evidence(f"Mira wrote “{quote}”.", evidence)


def test_quote_returns_the_line_that_matched():
    status, snippets, _ = verify_against_evidence(
        "Mira wrote “release ready”.",
        "Nora wrote “release ready”.\nMira wrote “release ready”.",
    )
    assert status == AnswerStatus.CONFIRMED
    assert snippets == ("release ready ← Mira wrote “release ready”.",)


@pytest.mark.parametrize("dash", ["-", "–", "—"])
def test_delivery_range_accepts_common_dash_forms(dash):
    status, _, _ = verify_against_evidence(
        f"Срок поставки — 10 {dash} 20 дней.",
        "Срок поставки — 10-20 дней.",
    )
    assert status == AnswerStatus.CONFIRMED


def test_delivery_range_requires_the_whole_range():
    with pytest.raises(ValueError, match="unsupported exact claim"):
        verify_against_evidence(
            "Срок поставки — 10—20 дней.", "Срок поставки — 10—30 дней."
        )


def test_lowercase_english_words_are_not_treated_as_proper_names():
    status, _, _ = verify_against_evidence(
        "the warehouse holds 12 bolts.", "the warehouse has 12 bolts."
    )
    assert status == AnswerStatus.CONFIRMED


@pytest.mark.parametrize(("identifier", "other"), [
    ("AB.CD.EF", "AB.CD.EG"),
    ("AB/CD/EF", "AB/CD/EG"),
    ("Ab-12-CD", "Ab-12-CE"),
])
def test_identifier_segments_are_checked_together(identifier, other):
    answer = f"Статус записи {identifier} обновлён."
    status, _, _ = verify_against_evidence(answer, answer)
    assert status == AnswerStatus.CONFIRMED
    with pytest.raises(ValueError, match="unsupported exact claim"):
        verify_against_evidence(answer, f"Статус записи {other} обновлён.")


@pytest.mark.parametrize("dirty", [123, True, ["Ответов 450."], b"450", {"a": 1}])
def test_dirty_answer_type_abstains_not_crashes(dirty):
    # Direct callers get the documented ValueError abstention, never
    # AttributeError/TypeError (textbook experiment, 2026-12-15).
    with pytest.raises(ValueError, match="must be text"):
        verify_against_evidence(dirty, "Ответов 450.")


@pytest.mark.parametrize("dirty", [123, True, ["Ответов 450."], b"450"])
def test_dirty_evidence_type_abstains_not_crashes(dirty):
    with pytest.raises(ValueError, match="must be text"):
        verify_against_evidence("Ответов 450.", dirty)


def test_none_inputs_still_abstain_as_empty():
    with pytest.raises(ValueError, match="no evidence"):
        verify_against_evidence("Ответов 450.", None)
    with pytest.raises(ValueError, match="no exact claims"):
        verify_against_evidence(None, "Ответов 450.")


def test_huge_digit_claim_abstains_instead_of_bloating_snippet():
    answer = "Ответов " + "9" * 100000 + "."
    with pytest.raises(ValueError, match="too long"):
        verify_against_evidence(answer, answer.lower())
