"""Correction detection: German markers, hypothetical/quoted guards.

Probed 2026-12-16: is_correction_text knew Russian/English markers only,
so a German correction («ich habe mich geirrt») earned no correction
weight, while hypothetical («если это ошибка, скажи»), quoted
(«она написала "это ошибка"»), third-person-attributed («он сказал:
это ошибка») and interrogative («правильно так говорить?») mentions
were counted as the speaker correcting the record.
"""

from core.text_utils import is_correction_text


def test_german_corrections_count():
    for text in (
        "ich habe mich geirrt, ich wohne in Hamburg",
        "ich lag falsch: es ist Hamburg",
        "das war mein Fehler, richtig ist Hamburg",
        "das war ein Fehler in meinen Daten",
        "Korrektur: die Adresse ist eine andere",
        "in Wirklichkeit wohne ich in Hamburg",
    ):
        assert is_correction_text(text) is True, text


def test_german_ordinary_and_negated_do_not_count():
    for text in (
        "ich habe mich nicht geirrt",
        "das ist kein Fehler",
        "keine Korrektur: alles bleibt",
        "der Fehler im Code ist behoben",
        "Hamburg ist eine Stadt in Deutschland",
    ):
        assert is_correction_text(text) is False, text


def test_hypothetical_mentions_do_not_count():
    for text in (
        "если это ошибка, скажи мне",
        "если бы это была ошибка, я бы исправил",
        "if I was wrong, tell me",
        "wenn ich mich geirrt habe, sag es mir",
    ):
        assert is_correction_text(text) is False, text


def test_honest_assertion_after_conditional_idiom_still_counts():
    # «если честно» = "to be honest": an assertion, not a hypothesis.
    assert is_correction_text("если честно, это ошибка в адресе") is True
    assert is_correction_text("я не знал это ошибка") is True


def test_quoted_and_attributed_mentions_do_not_count():
    for text in (
        "она написала «это ошибка» в чате",
        'он написал "это ошибка" вчера',
        "он сказал: это ошибка",
        "he said I was wrong",
        "sie sagte, ich habe mich geirrt",
    ):
        assert is_correction_text(text) is False, text


def test_unquoted_assertion_beside_quote_still_counts():
    assert is_correction_text(
        "она написала «это ошибка», и правда: это ошибка, адрес другой"
    ) is True


def test_interrogative_mentions_do_not_count():
    for text in (
        "правильно так говорить?",
        "это ошибка?",
        "was that wrong, i was wrong?",
    ):
        assert is_correction_text(text) is False, text


def test_assertion_after_question_still_counts():
    assert is_correction_text(
        "это ошибка? да, исправление: адрес другой") is True
    assert is_correction_text("это ошибка, адрес другой") is True
