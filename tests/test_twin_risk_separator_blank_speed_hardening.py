"""Twin-risk separator/blank/speed hardening (2026-12-17 probe).

Separator punctuation, unassigned/private-use glyphs and enclosing
marks hid twins from the flag-only detector (ad_min/admin,
ad<U+FFF0>min/admin, ad<U+0488>min/admin all read unrelated), and
flag_twin_candidates recomputed the heavy candidate side per pair
(~0.31s per 300 existing, ~10s at the 10000 cap). Flag-only
semantics unchanged: nothing merges, auto_merge stays False.
"""
import time

import pytest

from core.twin_risk import assess_twin_risk, flag_twin_candidates

SEPARATOR_TWINS = [
    ("ad_min", "admin"), ("ad-min", "admin"), ("ad.min", "admin"),
    ("ad/min", "admin"), ("ad|min", "admin"), ("a_d_m_i_n", "admin"),
    ("ad_min", "ad-min"), ("well-known", "wellknown"),
    ("don't", "dont"), ("admin!", "admin"), ("(admin)", "admin"),
]
BLANK_MARK_TWINS = [
    ("ad\ufff0min", "admin"), ("ad\ue000min", "admin"),
    ("ad\u0488min", "admin"), ("ad\u0489min", "admin"),
    ("ad\ua670min", "admin"),
]


@pytest.mark.parametrize("a,b", SEPARATOR_TWINS + BLANK_MARK_TWINS)
def test_separator_blank_mark_twins_flag(a, b):
    r = assess_twin_risk(a, b)
    assert r.kind == "respelling" and r.flag and not r.auto_merge


@pytest.mark.parametrize("a,b", [
    ("hello", "world"), ("admin-1", "admin-2"),
    ("память", "журнал"), ("C++", "C"), ("\ufff0", "\ue000"),
])
def test_controls_still_unrelated(a, b):
    r = assess_twin_risk(a, b)
    assert not r.flag and r.level == "none" and not r.auto_merge


def test_flag_candidates_heavy_candidate_not_recomputed():
    existing = [f"token{i}xyz" for i in range(300)]
    start = time.time()
    flagged = flag_twin_candidates("v" * 200, existing)
    elapsed = time.time() - start
    assert flagged == []
    # Was ~0.31s when the candidate side was rebuilt per pair.
    assert elapsed < 0.10


def test_flag_candidates_still_flags_and_dedupes():
    flagged = flag_twin_candidates(
        "admin", ["ad_min", "ad_min", "zzz", "admin"])
    assert [token for token, _ in flagged] == ["ad_min"]
    assert flagged[0][1].flag and not flagged[0][1].auto_merge
