"""AU/AX/AY adversarial verifier cases (Luna, 2026-12-15).

A number borrowed from an unrelated fact, a date in another format, a
quote with a changed word and a negated clause must all end unknown;
honest exact claims in noisy unicode evidence still confirm.
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence


def test_number_from_unrelated_fact_does_not_confirm():
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "У события было 17 страниц",
            "Событие посетили 17 человек. В соседней заметке — 42 страницы")


def test_date_in_other_format_and_changed_quote_abstain():
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "Дата события — 2024-03-03", "Дата: 3 марта 2024 года")
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "«Система работает без сбоев»", "«Система работает стабильно»")


def test_negated_answer_not_supported_by_positive_evidence():
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "Система не работает, код 17", "Система работает, код 17")
    # The same negation stated in evidence confirms honestly.
    status, _, _ = verify_against_evidence(
        "Система не работает, код 17", "Система не работает, код 17")
    assert status is AnswerStatus.CONFIRMED


def test_unicode_noise_duplicates_and_empty_lines_still_confirm():
    evidence = ("Код проекта 777. Город: Киото. Символ: 雪. Имя: Zoë.\n\n\n"
                "Код проекта 777. Примечание: café — уже готово.")
    status, snippets, _ = verify_against_evidence(
        "Код проекта 777.", evidence)
    assert status is AnswerStatus.CONFIRMED
    assert snippets


def test_reverse_negation_and_clause_anchor_abstain():
    # BC: positive answer, negated evidence must not confirm.
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "Ответов 450 штук.", "Ответов не 450 штук, а 451.")
    # BD: number belongs to project A clause, not project B.
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "Срок проекта B — 12 месяцев.",
            "Проект A — 12 месяцев; проект B — срок не указан.")


def test_outdated_evidence_does_not_confirm_current_answer():
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "В каноне 450 ответов.",
            "В каноне 450 ответов, сейчас устарело.")
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "В каноне 450 ответов.",
            "Значение отменено: в каноне 450 ответов.")
    # Same outdated framing on both sides confirms honestly.
    status, _, _ = verify_against_evidence(
        "Раньше в каноне 450 ответов, устарело.",
        "Раньше в каноне 450 ответов, устарело.")
    assert status is AnswerStatus.CONFIRMED


def test_contrastive_modifier_distinguishes_entity():
    # BE: topic anchors match, but первого != второго.
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "У первого автора в каноне 450 ответов",
            "У второго автора в каноне 450 ответов")
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "Другой автор написал 450 ответов в каноне",
            "Автор написал 450 ответов в каноне")
    status, _, _ = verify_against_evidence(
        "У первого автора в каноне 450 ответов",
        "У первого автора в каноне 450 ответов")
    assert status is AnswerStatus.CONFIRMED


def test_sentence_initial_name_is_checked():
    # BF: an invented name at sentence start must not ride on a
    # true number; common starters and honest initials still pass.
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "Берлин — город, в каноне 450 ответов",
            "Гамбург — город, в каноне 450 ответов")
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "Кариф написал 450 ответов в каноне",
            "Велан написал 450 ответов в каноне")
    for answer in ("Канон содержит 450 ответов",
                   "Сегодня в каноне 450 ответов"):
        status, _, _ = verify_against_evidence(
            answer, "В каноне 450 ответов")
        assert status is AnswerStatus.CONFIRMED


def test_curly_quotes_and_unicode_digits_abstain():
    # BH: “...” is a quote claim like «...»; foreign digit shapes
    # are not silently folded into a confirmation.
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "Он сказал “рост из малого”, в каноне 450 ответов",
            "В каноне 450 ответов")
    status, _, _ = verify_against_evidence(
        "Он сказал “рост из малого”, в каноне 450 ответов",
        "Он сказал «рост из малого», в каноне 450 ответов")
    assert status is AnswerStatus.CONFIRMED
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "В отчёте сказано: “В резерве ١٬٢٤٩ единиц; дата — 17 мая”",
            "В отчёте: “В резерве 1,248 единиц”. Дата не указана")


def test_hyphenated_id_is_whole_claim_in_noise():
    # BI: B-17 is an ID, not the number 17; noisy evidence with the
    # exact supporting clause confirms, B-71 noise alone does not.
    status, _, _ = verify_against_evidence(
        "Лот B-17 отправлен 4 июня",
        "B-17 создан 4 июня. B-71 отправлен 4 июля. "
        "Лот B-17 отправлен 4 июня. Запрос Q-9 закрыт 2 мая. "
        "B-17 проверен 5 июня")
    assert status is AnswerStatus.CONFIRMED
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "Лот B-17 отправлен 4 июня",
            "B-17 создан 4 июня. B-71 отправлен 4 июля")


def test_multi_segment_id_suffix_is_part_of_claim():
    # BJ/BM (Luna, 2026-12-15): ZX-41-B truncated to ZX-41 let a
    # ZX-41-C ticket confirm on ZX-41-B evidence.
    status, _, _ = verify_against_evidence(
        "В первой партии было 12 единиц, во второй — 7; "
        "билет ZX-41-B не выдавался",
        "В первой партии было 12 единиц, во второй — 7; "
        "билет ZX-41-B не выдавался")
    assert status is AnswerStatus.CONFIRMED
    for answer, evidence in (
            ("Билет ZX-41-C выдан.", "Билет ZX-41-B выдан."),
            ("Код AB-12-CD-34 готов.", "Код AB-12-XY-99 готов."),
            ("В первой партии было 7 единиц, во второй — 12",
             "В первой партии было 12 единиц, во второй — 7")):
        with pytest.raises(ValueError, match="unsupported"):
            verify_against_evidence(answer, evidence)
    status, _, _ = verify_against_evidence(
        "Код AB-12-CD-34 готов.", "Код AB-12-CD-34 готов.")
    assert status is AnswerStatus.CONFIRMED


def test_dash_before_number_keeps_its_anchors():
    # BJ: "Ответов — 450" abstained even on verbatim evidence because
    # the em dash isolated the number from its anchor words.
    status, _, _ = verify_against_evidence(
        "Ответов — 450.", "Ответов — 450.")
    assert status is AnswerStatus.CONFIRMED
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence("Книг — 450.", "Ответов — 450.")


def test_entity_letter_and_name_bind_to_evidence_sentence():
    # BJ/BN: project B's term is not project A's, and a name merely
    # mentioned nearby does not carry the number's sentence.
    for answer, evidence in (
            ("Срок проекта B — 12 месяцев.",
             "Проект A — 12 месяцев; проект B — срок указан позже."),
            ("Срок проекта B: 12 месяцев.",
             "Проект A: 12 месяцев; проект B: срок указан позже."),
            ("Автор — Кариф, ответов 450.",
             "Автор — Велан, ответов 450. Кариф упомянут рядом."),
            ("Mira Chen сказала: ‘The current fee is $50.’",
             "Mira Chen said, ‘The current fee is $40.’ "
             "The fee was revised to $50 on 2 May 2025.")):
        with pytest.raises(ValueError, match="unsupported"):
            verify_against_evidence(answer, evidence)
    status, _, _ = verify_against_evidence(
        "Срок проекта B — 12 месяцев.",
        "Проект B — 12 месяцев; проект A — срок указан позже.")
    assert status is AnswerStatus.CONFIRMED


def test_dotted_slash_id_and_version_are_whole_claims():
    # BO (2026-12-15): A.B.C.D / A/B/C extracted no claim, so a true
    # neighbouring number confirmed an invented ID; 2.5.1 truncated
    # to 2.5 abstained even on verbatim evidence.
    for answer, evidence in (
            ("Код A.B.C.D готов, единиц 12.",
             "Код A.B.C.E готов, единиц 12."),
            ("Код A/B/C готов, единиц 12.",
             "Код A/B/D готов, единиц 12."),
            ("Версия 2.5.1 готова, сборка 12.",
             "Версия 2.5.2 готова, сборка 12.")):
        with pytest.raises(ValueError, match="unsupported"):
            verify_against_evidence(answer, evidence)
    for text in ("Код A.B.C.D готов, единиц 12.",
                 "Код A/B/C готов, единиц 12.",
                 "Версия 2.5.1 готова, сборка 12.",
                 "Выбор и/или отказ, ответов 450."):
        status, _, _ = verify_against_evidence(text, text)
        assert status is AnswerStatus.CONFIRMED


def test_date_alone_in_clause_uses_sentence_anchors():
    # BS (Luna, 2026-12-15): a comma isolated the date from every
    # anchor, so even verbatim evidence abstained; Northstar-2 is
    # not Northstar.
    status, _, _ = verify_against_evidence(
        "As of 2025-01-01, Project Northstar is active.",
        "As of 2025-01-01, Project Northstar is active.")
    assert status is AnswerStatus.CONFIRMED
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "As of 2025-01-01, Project Northstar is active.",
            "On 2024-01-01, Project Northstar was active. "
            "On 2025-01-01, Project Northstar-2 was active.")


def test_negated_approval_with_similar_id_abstains():
    # BR (Luna, 2026-12-15): did-not-approve ZX-41-B plus approved
    # ZX-41-8 must not confirm approval of ZX-41-B.
    with pytest.raises(ValueError, match="unsupported"):
        verify_against_evidence(
            "Dr. Mira Chen approved ZX-41-B on 2024-06-18.",
            "Dr. Mira Chen did not approve ZX-41-B on 2024-06-18; "
            "she approved ZX-41-8.")
    status, _, _ = verify_against_evidence(
        "Dr. Mira Chen approved ZX-41-B on 2024-06-18.",
        "Dr. Mira Chen approved ZX-41-B on 2024-06-18.")
    assert status is AnswerStatus.CONFIRMED
