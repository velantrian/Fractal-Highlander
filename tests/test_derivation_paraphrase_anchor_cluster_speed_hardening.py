"""Paraphrase anchor-cluster speed (probed 2026-12-16).

The greedy closest-cluster search scanned every hit of every anchor
for every seed hit: a repeated anchor word in a long window made it
O(seeds x hits) -- 0.38s at 1600 repeats of one word, minutes at the
5-line x 20k-char window cap, although the evidence cap is 1M chars.
Nearest hit is now found by bisect (ties keep the smaller hit, as
min() over sorted hits did); numeric token values are cached per
distinct token.  Semantics unchanged: same best span/pair.
"""
import time

from core.adaptive_answer import AnswerStatus
from core.derivation_verifier import SourceLine, _paraphrase
from core.derivation_verifier import verify_with_derivation as verify


def test_repeated_anchor_long_window_bounded():
    line = ("alpha " * 3333)[:19998] + " 42 units"
    lines = [SourceLine(i + 1, line) for i in range(5)]
    start = time.time()
    result = _paraphrase("Alpha is 42 units", lines)
    assert time.time() - start < 5.0
    assert result is not None


def test_repeated_anchor_still_confirms_publicly():
    evidence = ("alpha " * 400) + "42 units"
    result = verify("Alpha is 42 units", evidence)
    assert result.status is AnswerStatus.CONFIRMED


def test_scattered_anchors_still_abstain():
    # Anchors present but never within span 32 of each other.
    filler = " ".join(["filler"] * 60)
    evidence = f"Alpha {filler} 42 units"
    result = verify("Alpha is 42 units", evidence)
    assert result.status is not AnswerStatus.CONFIRMED


def test_intervening_number_still_abstains():
    evidence = "Alpha has 7 beta and 42 units"
    result = verify("Alpha is 42 units", evidence)
    assert result.status is not AnswerStatus.CONFIRMED


def test_closest_cluster_wins_over_first_occurrence():
    # First Alpha is far from the number; a later Alpha is adjacent.
    filler = " ".join(["filler"] * 60)
    evidence = f"Alpha {filler} Alpha 42 units"
    result = verify("Alpha is 42 units", evidence)
    assert result.status is AnswerStatus.CONFIRMED
