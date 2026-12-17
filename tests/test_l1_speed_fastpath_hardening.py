"""L1 hostile-scan speed: C-speed fast paths, semantics unchanged.

Probed 2026-12-16: _inert/_text_digest/_has_visible were per-char
Python loops; 500 unique 10k-char rows took ~4.5s end to end and
10k x 1k rows ~7.6s. Fast paths (ASCII translate table, distinct-
glyph classification + translate, no-Latin/pure-ASCII digest,
visible-base regex) keep exact semantics: equivalence against the
old per-char oracle was checked over every codepoint in the probe
(hidden_files/l1-speed-fastpath-probe-2026-12-16-2145.py, HOLES=0).
"""
import hashlib
import time
import unicodedata

import pytest

import layers.l1_consolidation as l1
from core.text_utils import fold_seen_lookalikes


def _old_inert(text):
    out = []
    for ch in text:
        if (ch in l1._MC_VIRAMAS or ch in l1._FORMAT_MN
                or unicodedata.category(ch) == "Me"
                or "\ufe00" <= ch <= "\ufe0f"
                or "\U000e0100" <= ch <= "\U000e01ef"):
            continue
        out.append(" " if ch in l1._BLANK_GLYPHS
                   or unicodedata.category(ch) in l1._INVISIBLE else ch)
    return "".join(out)


def _old_digest(text):
    folded = fold_seen_lookalikes(
        unicodedata.normalize("NFKC", text).casefold())
    words = []
    for word in folded.split(" "):
        latin = sum(1 for ch in word if "a" <= ch <= "z")
        if latin:
            cyr = sum(1 for ch in word if "\u0400" <= ch <= "\u04ff")
            grk = sum(1 for ch in word if "\u0370" <= ch <= "\u03ff")
            if cyr > latin:
                word = word.translate(l1._LATIN_TO_CYRILLIC)
            elif grk > latin:
                word = word.translate(l1._LATIN_TO_GREEK)
            elif cyr or grk:
                word = word.translate(l1._CONFUSABLE_FOLD)
        words.append(word)
    return hashlib.sha256(" ".join(words).encode()).hexdigest()


SAMPLES = [
    "hello world", "\t\n\x00abc\x7f", "факт память", "αλφα βήτα",
    "пaмять pot рот", "fаct fact", "a\u20dd b\ufe0f c\ue000 d\u2800e",
    "😀 test 123", "... $ ___", "", "Straße İSTANBUL",
    "οa οοa оa ооa", "ＦＡＣＴ ｆａｃｔ", "\u034f\u180b\u115f x",
]


@pytest.mark.parametrize("text", SAMPLES)
def test_inert_matches_old_oracle(text):
    assert l1._inert(text) == _old_inert(text)


@pytest.mark.parametrize("text", SAMPLES)
def test_digest_matches_old_oracle(text):
    assert l1._text_digest(text) == _old_digest(text)


@pytest.mark.parametrize("text,expected", [
    ("hello", True), ("факт", True), ("123", True), ("😀", True),
    ("...", False), ("$ ___", False), ("", False),
    ("\u0301\u0302", False), ("\u2800", False),
])
def test_has_visible(text, expected):
    assert l1._has_visible(text) is expected


def test_ascii_controls_become_space_not_dropped():
    assert l1._inert("a\tb\nc\x00d") == "a b c d"


def test_mixed_script_digest_still_folds_twin():
    # Cyrillic а inside a Latin word folds to the honest spelling.
    assert l1._text_digest("fаct") == l1._text_digest("fact")
    assert l1._text_digest("пaмять") == l1._text_digest("память")


def test_hostile_scan_speed():
    # 200 unique 10k rows through inert+digest: old per-char loops
    # needed ~1.2s for this alone; fast paths are far under the cap.
    rows = [" ".join(f"w{i}x{j}" for j in range(1600))[:10_000]
            for i in range(200)]
    start = time.perf_counter()
    for row in rows:
        l1._inert(row)
        l1._text_digest(row)
    assert time.perf_counter() - start < 0.5
