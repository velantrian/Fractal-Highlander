"""Flag-only multi-glyph/caps twin detector (2026-12-16 23:05 CET).

Pins the explicit thresholds and the judgement boundary: detector
flags for review/NLI, auto_merge is never reachable, and no merge /
identity / dedupe semantics change (L1 identifier-like fold and
pure-alpha distinctness stay exactly as pinned before).
"""
import pytest

from core.twin_risk import (
    AUTO_MERGE_THRESHOLD, FLAG_THRESHOLD, assess_twin_risk,
    flag_twin_candidates,
)
from layers.l1_consolidation import _text_digest

TWIN_PURE = [("admin", "adrnin"), ("password", "passvvord"),
             ("learning", "leaming"), ("wave", "vvave"),
             ("client", "dient"), ("cloud", "doud")]
HONEST = [("burn", "bum"), ("cluster", "duster"), ("clock", "dock"),
          ("fern", "fem")]
TWIN_ID = [("admin-1", "adrnin-1"), ("password2", "passvvord2"),
           ("user_admin", "user_adrnin"), ("wave-9", "vvave-9")]
CAPS_CODE = [("Admin", "admin"), ("API", "api"), ("True", "true"),
             ("Observer", "observer")]
CONTROLS = [("admin", "user"), ("memory", "observer"), ("burn", "wave"),
            ("память", "журнал"), ("alpha", "beta"), ("admin-1", "admin-2"),
            ("wave_1", "wave_2"), ("cluster", "node"), ("Admin", "User"),
            ("API", "SDK"), ("morning", "evening"), ("config", "settings")]


@pytest.mark.parametrize("a,b", TWIN_PURE)
def test_pure_alpha_multiglyph_flags_review_never_merges(a, b):
    r = assess_twin_risk(a, b, context="prose")
    assert (r.kind, r.level, r.flag, r.auto_merge) == (
        "multi_glyph", "review", True, False)
    assert r.twin_score == FLAG_THRESHOLD == r.merge_fp_risk


@pytest.mark.parametrize("a,b", HONEST)
def test_honest_distinct_words_flag_review_only(a, b):
    # Flag FP by design at review level; the FP that matters --
    # auto-merge -- stays 0. This is why pure-alpha folding is
    # Велан's judgement, not a heuristic.
    r = assess_twin_risk(a, b, context="prose")
    assert r.flag and not r.auto_merge and r.level == "review"


@pytest.mark.parametrize("a,b", TWIN_ID)
def test_identifier_multiglyph_likely_twin(a, b):
    r = assess_twin_risk(a, b)  # auto infers identifier-like
    assert (r.level, r.twin_score, r.auto_merge) == ("likely_twin", 0.85, False)


@pytest.mark.parametrize("a,b", CAPS_CODE)
def test_caps_code_risk_not_same_word(a, b):
    r = assess_twin_risk(a, b, context="code")
    assert (r.kind, r.level, r.flag, r.auto_merge) == (
        "caps_only", "caps_code_risk", True, False)
    assert r.merge_fp_risk >= FLAG_THRESHOLD > r.twin_score


def test_caps_prose_shout_likely_twin_and_auto_acronym_risk():
    assert assess_twin_risk("память", "ПАМЯТЬ", context="prose").level == (
        "likely_twin")
    assert assess_twin_risk("admin", "ADMIN").level == "likely_twin"
    assert assess_twin_risk("API", "api").level == "caps_code_risk"
    assert assess_twin_risk("Admin", "admin").level == "review"


@pytest.mark.parametrize("a,b", CONTROLS)
def test_controls_never_flag(a, b):
    r = assess_twin_risk(a, b)
    assert not r.flag and not r.auto_merge and r.level == "none"


def test_identical_and_thresholds():
    r = assess_twin_risk("admin", "admin")
    assert r.level == "identical" and not r.flag and not r.auto_merge
    assert AUTO_MERGE_THRESHOLD > 1.0 >= FLAG_THRESHOLD


def test_mixed_caps_multiglyph_and_fullwidth_caps():
    assert assess_twin_risk("ADMIN-1", "adrnin-1").level == "likely_twin"
    assert assess_twin_risk("admin", "ＡＤＭＩＮ", context="prose").kind == (
        "caps_only")


def test_flag_candidates_queue_sorted_and_bounded():
    flagged = flag_twin_candidates(
        "adrnin-1", ["user", "admin-1", "adrnin-1", "bum"],
        context="identifier")
    assert [t for t, _ in flagged] == ["admin-1"]
    with pytest.raises(ValueError):
        flag_twin_candidates("x", ["y"] * 10_001)
    with pytest.raises(TypeError):
        assess_twin_risk("admin", 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        assess_twin_risk("admin", "adrnin", context="guess")


def test_semantics_unchanged_l1_still_identifier_only():
    # Detector addition must not drift existing judgement: pure-alpha
    # stays distinct in L1, identifier-like still folds there only.
    assert _text_digest("admin access") != _text_digest("adrnin access")
    assert _text_digest("burn note") != _text_digest("bum note")
    assert _text_digest("admin-1 access") == _text_digest("adrnin-1 access")
