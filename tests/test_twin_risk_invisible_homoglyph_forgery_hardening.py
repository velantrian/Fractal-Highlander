"""Twin-risk residual hardening (2026-12-17 probe).

Invisible/accent/padding respellings and homoglyph twins read
"unrelated", TwinRisk(auto_merge=True) and forged pickle scores
were mintable, a forged-eq context steered the branch, and
flag_twin_candidates materialised a generator past its cap before
refusing. Flag-only semantics unchanged: nothing merges.
"""
import pickle

import pytest

from core.twin_risk import TwinRisk, assess_twin_risk, flag_twin_candidates

HIDDEN_TWINS = [
    ("bu\u200brn", "bum"), ("burn", "bu\u200bm"),
    ("c\u200bluster", "duster"), ("v\u200bvelan", "welan"),
    ("bu\u0301rn", "bum"), ("burn ", "bum"), (" burn", "bum"),
    ("burn\n", "bum"), ("bu\u00adrn", "bum"), ("cl", "d"),
]


@pytest.mark.parametrize("a,b", HIDDEN_TWINS)
def test_invisible_padding_accent_multiglyph_flags(a, b):
    r = assess_twin_risk(a, b)
    assert r.flag and not r.auto_merge and r.kind == "multi_glyph"


@pytest.mark.parametrize("a,b", [
    ("аdmin", "admin"), ("ep1", "epl"), ("epO", "ep0"),
    ("l1", "I1"), ("O0", "00"),
])
def test_homoglyph_twins_flag(a, b):
    r = assess_twin_risk(a, b)
    assert (r.kind, r.flag, r.auto_merge) == ("homoglyph", True, False)


@pytest.mark.parametrize("a,b", [
    ("API", "api\u200b"), ("Admin", "admin "), ("café", "cafe"),
    ("deléte", "delete"),
])
def test_respelling_flags_review_or_likely(a, b):
    r = assess_twin_risk(a, b)
    assert r.kind == "respelling" and r.flag and not r.auto_merge


@pytest.mark.parametrize("a,b", [
    ("hello", "world"), ("S5", "SS"), ("admin-1", "admin-2"),
    ("память", "журнал"), ("\u200b", "\u200c"),
])
def test_controls_still_unrelated(a, b):
    r = assess_twin_risk(a, b)
    assert not r.flag and r.level == "none"


def test_forged_twinrisk_refused():
    with pytest.raises(ValueError):
        TwinRisk("multi_glyph", "likely_twin", 0.85, 0.35,
                 True, True, "x")
    with pytest.raises(ValueError):
        TwinRisk("multi_glyph", "likely_twin", 9.9, -1.0,
                 True, False, "x")
    with pytest.raises(ValueError):  # flag inconsistent with scores
        TwinRisk("unrelated", "none", 0.0, 0.0, True, False, "x")
    honest = assess_twin_risk("burn", "bum")
    assert pickle.loads(pickle.dumps(honest)) == honest


def test_forged_context_and_candidates_bounds():
    class Forged(str):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash("auto")

    with pytest.raises(ValueError):
        assess_twin_risk("Admin", "admin", context=Forged("prose"))
    with pytest.raises(TypeError):
        flag_twin_candidates("bum", "burn")

    consumed = [0]

    def gen():
        for i in range(20_000):
            consumed[0] += 1
            yield f"tok{i}"

    with pytest.raises(ValueError):
        flag_twin_candidates("bum", gen())
    assert consumed[0] == 10_001  # lazy cap, not full materialisation
    flagged = flag_twin_candidates("bum", ["burn", "burn"])
    assert [t for t, _ in flagged] == ["burn"]
