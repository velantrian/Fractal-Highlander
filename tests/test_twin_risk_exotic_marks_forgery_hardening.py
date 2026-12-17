"""Twin detector: non-Latin marks, internal spaces, overlapping
multi-glyph parses and forged TwinRisk rows (2026-12-17 probe,
HOLES 15/24 -> 0/24). Flag-only semantics unchanged: auto_merge
stays False and honest pairs still only reach review in prose."""
import pytest

from core.twin_risk import TwinRisk, assess_twin_risk


@pytest.mark.parametrize("a,b,context", [
    ("שָׁלוֹם", "שלום", "prose"),          # Hebrew niqqud
    ("سَلَام", "سلام", "prose"),            # Arabic harakat
    ("adـmin", "admin", "identifier"),      # Arabic tatweel
    ("admin\U000e0100", "admin", "identifier"),  # VS supplement
    ("ก๋า", "กา", "prose"),                 # Thai tone mark
    ("क़", "क", "prose"),                   # Devanagari nukta
    ("ad min", "admin", "identifier"),      # internal space
    ("ad\u00a0min", "admin", "identifier"),  # internal NBSP
    ("ad\u2009min", "admin", "identifier"),  # internal thin space
    ("admin\ufffd", "admin", "identifier"),  # replacement char
])
def test_exotic_respelling_flagged(a, b, context):
    risk = assess_twin_risk(a, b, context=context)
    assert risk.flag and not risk.auto_merge
    assert risk.kind == "respelling"


@pytest.mark.parametrize("a,b", [("vvv", "vw"), ("vvv", "wv"),
                                 ("rrn", "rm"), ("ccl", "cd")])
def test_overlapping_multi_glyph_parses(a, b):
    risk = assess_twin_risk(a, b, context="identifier")
    assert risk.flag and risk.kind == "multi_glyph"
    assert not risk.auto_merge


@pytest.mark.parametrize("row", [
    ("unrelated", "identical", 0.0, 0.0, False),
    ("identical", "identical", 0.0, 0.0, False),
    ("multi_glyph", "none", 0.9, 0.0, True),
    ("caps_only", "caps_code_risk", 0.9, 0.1, True),
    ("homoglyph", "likely_twin", 0.5, 0.5, True),
])
def test_forged_rows_refused(row):
    kind, level, twin, fp, flag = row
    with pytest.raises(ValueError):
        TwinRisk(kind, level, twin, fp, flag, False, "x")


def test_emitted_rows_still_constructible():
    # Reason is bound to the emitted strings per row (2026-12-17):
    # a genuine row needs its genuine reason, not a placeholder.
    risk = TwinRisk("multi_glyph", "likely_twin", 0.85, 0.35,
                    True, False,
                    "identifier-like rn/m, cl/d or vv/w twin")
    assert risk.flag and not risk.auto_merge


def test_controls_unchanged():
    assert not assess_twin_risk("hello", "world").flag
    assert not assess_twin_risk("admin", "admin",
                                context="identifier").flag
    honest = assess_twin_risk("burn", "bum", context="prose")
    assert honest.flag and honest.level == "review"
    assert not honest.auto_merge
