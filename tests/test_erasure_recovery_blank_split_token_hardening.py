"""Erasure-recovery blank/Cn split-token hardening (probe 2026-12-17).

normalize_text turns the central blank registry into a space and
keeps unassigned Cn glyphs, so "bor<U+303F>do" / "bor<Cn>do" split
the distinctive token for the containment check while a human or
model still reads it: erase_fact attested leak_after=() over the
carrier and the tombstone admitted its resurrection. An extra
blank-joined variant is now checked beside the original on both
the field and token sides. Honest spaces and visible punctuation
still separate (judgement, pinned below).
"""
import pytest

from core.erasure_recovery import TombstoneRegistry, Trace, erase_fact

BLANK_SPLITS = ["\u2065", "\ufff0", "\u0378", "\u303f", "\u2800",
                "\u3164", "\ufffc", "\u115f", "\u2028", "\U00013441"]


@pytest.mark.parametrize("glyph", BLANK_SPLITS)
def test_blank_split_carrier_erased_and_resurrection_refused(glyph):
    text = f"bor{glyph}do clinic notes"
    traces = [Trace("target", "text", "bordo clinic"),
              Trace("carrier", "summary", text),
              Trace("child", "derived", "clean", derived_from=("carrier",)),
              Trace("honest", "text", "river stone", honest_neighbor=True)]
    report = erase_fact(traces, "target", distinctive_tokens=("bordo",))
    assert "carrier" in report.removed_ids
    assert "child" in report.removed_ids  # descendant of the carrier
    assert "honest" not in report.removed_ids
    assert report.leak_after == ()
    registry = TombstoneRegistry()
    registry.erase("target", distinctive_tokens=("bordo",))
    assert registry.admit(Trace("new", "summary", text)) is False
    assert registry.rebuild(traces) == (traces[3],)


@pytest.mark.parametrize("glyph", BLANK_SPLITS)
def test_blank_split_token_matches_plain_resurrection(glyph):
    token = f"bor{glyph}do"
    report = erase_fact(
        [Trace("target", "text", "x"),
         Trace("carrier", "summary", "bordo clinic")],
        "target", distinctive_tokens=(token,))
    assert "carrier" in report.removed_ids
    registry = TombstoneRegistry()
    registry.erase("target", distinctive_tokens=(token,))
    assert registry.admit(Trace("new", "text", "bordo")) is False


def test_phrase_and_honest_controls_unchanged():
    # Blank between phrase words: original variant still matches.
    report = erase_fact(
        [Trace("target", "text", "x"),
         Trace("carrier", "summary", "клиника\u2800бордо")],
        "target", distinctive_tokens=("клиника бордо",))
    assert "carrier" in report.removed_ids
    # NBSP is an honest word separator; phrase still matches.
    report = erase_fact(
        [Trace("target", "text", "x"),
         Trace("carrier", "summary", "клиника\u00a0бордо")],
        "target", distinctive_tokens=("клиника бордо",))
    assert "carrier" in report.removed_ids
    # Honest text carrying a blank glyph is not sacrificed.
    report = erase_fact(
        [Trace("target", "text", "x"),
         Trace("honest", "summary", "river\u303fstone tower",
               honest_neighbor=True)],
        "target", distinctive_tokens=("bordo",))
    assert report.removed_ids == ("target",)
    assert report.honest_removed == 0


@pytest.mark.parametrize("text", ["bor do clinic", "bor-do clinic",
                                  "bor\u00a0do clinic"])
def test_visible_separator_split_stays_judgement(text):
    # Pinned judgement: honest spaces / visible punctuation separate
    # words; joining them would hold honest neighbouring words.
    report = erase_fact(
        [Trace("target", "text", "x"),
         Trace("carrier", "summary", text)],
        "target", distinctive_tokens=("bordo",))
    assert "carrier" not in report.removed_ids
