"""Twin-risk symbol-separator + heavy-scan speed hardening.

2026-12-17 probe (HOLES=17/25 before): math/currency/modifier
symbols between word chars hid twins ("ad+min"/"admin" unrelated
while "ad-min" flagged), and flag_twin_candidates paid the
multi-glyph variant explosion plus a per-char category scan for
every heavy existing token (~1.34 s per 300 distinct "v"*500
tokens, ~35 s extrapolated at the 10 000 cap; duplicates were
recomputed per copy). Fixes: internal-only Sm/Sk/Sc separator
drop (edge symbols stay part of the name: "C++"/"C", "$100"/"100"
pinned distinct), broken-bar pipe twin, ASCII translate fast path
in _normalised, skeleton length-range prefilter, duplicate memo.
Flag-only semantics unchanged: auto_merge stays False.
"""
import time

import pytest

from core.twin_risk import (
    _normalised, _skeleton_length_range, _skeletons,
    assess_twin_risk, flag_twin_candidates)

SYMBOL_TWINS = [
    ("ad+min", "admin"), ("ad=min", "admin"), ("ad<min", "admin"),
    ("ad>min", "admin"), ("ad$min", "admin"), ("ad€min", "admin"),
    ("ad←min", "admin"), ("ad¦min", "admin"), ("ad¬min", "admin"),
    ("ad±min", "admin"), ("ad×min", "admin"), ("ad÷min", "admin"),
    ("user+1", "user1"), ("a<=b", "ab"), ("x$1", "x1"),
    ("ad++min", "admin"), ("ad+-min", "admin"),
]


@pytest.mark.parametrize("a,b", SYMBOL_TWINS)
def test_internal_symbol_separator_twins_flag(a, b):
    r = assess_twin_risk(a, b)
    assert r.kind == "respelling" and r.flag and not r.auto_merge


@pytest.mark.parametrize("a,b", [
    # Edge symbols are part of the name, visible-meaning glyphs
    # (So/Lm/No) never collapse.
    ("C++", "C"), ("$100", "100"), ("admin+", "admin"),
    ("ad©min", "admin"), ("ad°min", "admin"), ("ad★min", "admin"),
    ("adʰmin", "admin"), ("h₂o", "ho"), ("a²", "a"),
    ("admin", "user"),
])
def test_edge_and_meaning_glyphs_stay_distinct(a, b):
    r = assess_twin_risk(a, b)
    assert not r.flag and not r.auto_merge


def test_ascii_normalised_fast_path_forms():
    assert _normalised("Ad+Min") == "admin"
    assert _normalised("C++") == "c++"
    assert _normalised("$100") == "$100"
    assert _normalised(" well-known ") == "wellknown"
    assert _normalised("a\tb c") == "abc"


def test_skeleton_length_range_never_prunes_true_match():
    bases = ["admin", "burn", "clear", "welcome", "cluster",
             "velan", "memory", "clerk", "river"]
    subs = [("m", "rn"), ("d", "cl"), ("w", "vv"), ("l", "1"),
            ("o", "0"), ("rn", "m"), ("cl", "d"), ("vv", "w")]
    checked = 0
    for base in bases:
        for old, new in subs:
            twin = base.replace(old, new)
            na, nb = _normalised(base), _normalised(twin)
            if not (_skeletons(na) & _skeletons(nb)):
                continue
            checked += 1
            lo_a, hi_a = _skeleton_length_range(na)
            lo_b, hi_b = _skeleton_length_range(nb)
            assert lo_a <= hi_b and lo_b <= hi_a, (base, twin)
    assert checked >= 20


def test_heavy_existing_scan_is_fast():
    heavy = ["v" * 500 + str(i) for i in range(300)]
    start = time.perf_counter()
    assert flag_twin_candidates("admin", heavy) == []
    # Was ~1.34 s before the prefilter + ASCII fast path.
    assert time.perf_counter() - start < 0.25


def test_duplicate_heavy_existing_assessed_once():
    start = time.perf_counter()
    assert flag_twin_candidates("admin", ["rn" * 256] * 300) == []
    assert time.perf_counter() - start < 0.25


def test_flag_scan_still_finds_real_twins_among_heavy():
    existing = ["v" * 500 + str(i) for i in range(50)]
    existing += ["ad+min", "bum", "admin"]
    flagged = flag_twin_candidates("admin", existing)
    assert [token for token, _ in flagged] == ["ad+min"]
    flagged = flag_twin_candidates("burn", existing)
    assert [token for token, _ in flagged] == ["bum"]
