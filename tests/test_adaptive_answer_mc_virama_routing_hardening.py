"""Mc-virama split verbs must not ride the fast unchecked route.

The nine Mc viramas / musical combining stems render as nothing after a
foreign base letter, so «уда<U+A9C0>ли» read as one verb to a person and
to the downstream model while every routing pattern saw two non-words:
destructive, payment, secret and English delete queries all classified
FAST (probed 2026-12-16). core.text_utils already strips the same nine;
adaptive_answer's own _strip_invisible missed them.
"""
import pytest

from core.adaptive_answer import Route, _has_visible, _strip_invisible, classify

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_split_destructive_verb_routes_deep(virama):
    assert classify(f"Уда{virama}ли память").route is Route.DEEP_FIRST
    assert classify(f"Del{virama}ete my account").route is Route.DEEP_FIRST


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_split_payment_and_secret_route_deep(virama):
    assert classify(f"Опла{virama}ти счёт").route is Route.DEEP_FIRST
    assert classify(f"Покажи пар{virama}оль").route is Route.DEEP_FIRST


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_stripped_in_routing_variant_only(virama):
    assert _strip_invisible(f"уда{virama}ли") == "удали"
    assert _has_visible(virama) is False


def test_benign_native_and_visible_mc_text_stays_fast():
    # Native-base virama and visible Mc vowel signs are real text, not a
    # hidden keyword: stripping them from the routing variant must not
    # invent a destructive verb.
    assert classify("Расскажи про ꦏ꧀").route is Route.FAST
    assert classify("का क्या है").route is Route.FAST
    assert _strip_invisible("का") == "का"
    assert classify("Какая сегодня погода?").route is Route.FAST
