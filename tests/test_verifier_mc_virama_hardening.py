"""Mc-virama twins in the verifier eligibility gate.

Before the fix all nine Mc viramas / musical stems passed _is_invisible,
so "s1" + U+A9C0 was an eligible parallel source beside honest "s1",
a twin owner_scope was accepted as the verifier's own scope, virama
glyphs lived in source text/date/conflict_key/supersedes, and a virama
in answer/quote bypassed ERR_INVISIBLE_INPUT. Visible Mc vowel signs
(U+093E) and Cyrillic text stay legal.
"""
import pytest

from core.verifier import HighlanderVerifier, Source

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]
TEXT = "Velan lives in Hamburg."


@pytest.mark.parametrize("ch", VIRAMAS)
def test_mc_virama_source_id_not_eligible(ch):
    v = HighlanderVerifier()
    assert not v.is_eligible(Source(source_id="s1" + ch, text=TEXT))
    assert v.is_eligible(Source(source_id="s1", text=TEXT))


@pytest.mark.parametrize("ch", VIRAMAS)
def test_mc_virama_owner_scope_refused(ch):
    with pytest.raises(ValueError):
        HighlanderVerifier(owner_scope="velan:highlander_dev" + ch)


@pytest.mark.parametrize("ch", VIRAMAS)
def test_mc_virama_text_date_keys_not_eligible(ch):
    v = HighlanderVerifier()
    assert not v.is_eligible(Source(source_id="s1", text=TEXT + ch))
    assert not v.is_eligible(Source(source_id="s1", text=TEXT,
                                    date="2026-12-15" + ch))
    assert not v.is_eligible(Source(source_id="s1", text=TEXT,
                                    conflict_key="k1" + ch))
    assert not v.is_eligible(Source(source_id="s1", text=TEXT,
                                    supersedes="s0" + ch))


@pytest.mark.parametrize("ch", VIRAMAS)
def test_mc_virama_answer_quote_invisible(ch):
    v = HighlanderVerifier()
    src = [Source(source_id="s1", text=TEXT)]
    r = v.verify_quote_answer(TEXT + ch, TEXT, src)
    assert (r.status, r.reason) == ("UNKNOWN", "ERR_INVISIBLE_INPUT")
    r = v.verify_quote_answer(TEXT, TEXT + ch, src)
    assert (r.status, r.reason) == ("UNKNOWN", "ERR_INVISIBLE_INPUT")


def test_visible_mc_and_cyrillic_stay_legal():
    v = HighlanderVerifier(owner_scope="velan:highlander_dev")
    src = Source(source_id="s1\u093e", text="Велан живёт в Гамбурге.")
    assert v.is_eligible(src)
    r = v.verify_quote_answer("Велан живёт в Гамбурге.",
                              "Велан живёт в Гамбурге.", [src])
    assert r.status == "CONFIRMED"
