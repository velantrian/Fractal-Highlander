"""Whole-sentence span matching must stay linear, verdicts unchanged.

Regression (probe 2026-12-17): _match_whole_sentence_span re-joined
and re-normalised sentences[i:j+1] for every (i, j), so verifying a
long verbatim quote was quadratic -- 14k chars 86ms, 28k 288ms,
56k 1.1s, 140k 7.1s (cap is 200k). The fast answer path must not
stall on a long quote. Fixed at the root in core/verifier.py:
normalise each sentence once, find q_norm in the joined
normalisation, accept only occurrences whose distance to the span's
sentence boundaries is all _PUNCT_EDGE characters, first match
(smallest start, then smallest end) as before. Differential fuzz
against the old algorithm: 0 mismatches / 4000 cases.
"""
import random
import time

import pytest

from core.verifier import (
    HighlanderVerifier,
    Source,
    normalize_text,
    split_sentences,
)

_PUNCT_EDGE = " .!?;,:—–-\"'«»()[]"
_match = HighlanderVerifier._match_whole_sentence_span


def _old_match(quote, source_text):
    q_norm = normalize_text(quote).strip(_PUNCT_EDGE)
    if not q_norm:
        return None
    sentences = split_sentences(source_text)
    for i in range(len(sentences)):
        for j in range(i, len(sentences)):
            raw_span = " ".join(sentences[i:j + 1])
            joined = normalize_text(raw_span).strip(_PUNCT_EDGE)
            if joined == q_norm:
                return raw_span
            if len(joined) > len(q_norm) + 4:
                break
    return None


@pytest.mark.parametrize("quote,source,want", [
    ("The drug works after meals.",
     "Intro here. The drug works after meals. Outro.", 
     "The drug works after meals."),
    ("hello world", ".hello world.", ".hello world."),
    ("hello world", "... — hello world.", "... — hello world."),
    ("hello world", "Say hello world now.", None),
    ("hello world", "hello. world.", None),
    ("one two three.", "one two. three.", None),
    ("one two. three.", "one two. three.", "one two. three."),
    ("Препарат работает после еды.",
     "Препарат работает после еды.", "Препарат работает после еды."),
    ("ёлка стоит", "Ёлка стоит.", "Ёлка стоит."),
    ("missing text", "hello world.", None),
    ("...", "hello world.", None),
])
def test_span_match_exact(quote, source, want):
    assert _match(quote, source) == want


def test_span_match_differential_fuzz():
    pool = [
        "The drug works after meals.", "It helps adults.", "...", "—",
        "«Hello» world!", "Препарат работает после еды.", "Ёлка стоит.",
        ".hello there", "world.", "a b c.", "x.", "Hello world.",
        "hello   WORLD", "(note) value 5.", "Wait; really?", "one",
        "two three", "— dash —", "«quoted»",
    ]
    rng = random.Random(20261217)
    for _ in range(2000):
        sents = [rng.choice(pool) for _ in range(rng.randint(1, 6))]
        src = " ".join(sents)
        mode = rng.randint(0, 3)
        if mode == 0:
            a = rng.randint(0, len(sents) - 1)
            b = rng.randint(a, len(sents) - 1)
            quote = " ".join(sents[a:b + 1])
        elif mode == 1:
            quote = rng.choice(pool)
        elif mode == 2:
            quote = src[rng.randint(0, max(0, len(src) - 1)):]
        else:
            quote = " ".join(rng.choice(pool)
                             for _ in range(rng.randint(1, 3)))
        assert _match(quote, src) == _old_match(quote, src), (src, quote)


def test_long_verbatim_quote_is_not_quadratic():
    src = "The drug works after meals. " * 5000  # 140k chars
    t0 = time.perf_counter()
    result = HighlanderVerifier().verify_quote_answer(
        "The drug works after meals.", src, [Source("s1", src)])
    elapsed = time.perf_counter() - t0
    assert result.status == "CONFIRMED"
    # Was ~7.1s before the fix; linear scan is ~0.2s. Generous bound
    # for loaded CI, still far below the quadratic regime.
    assert elapsed < 2.0


def test_long_source_short_quote_still_confirms():
    src = "Filler sentence here. " * 2000 + "The drug works after meals."
    result = HighlanderVerifier().verify_quote_answer(
        "The drug works after meals.",
        "The drug works after meals.", [Source("s1", src)])
    assert result.status == "CONFIRMED"
