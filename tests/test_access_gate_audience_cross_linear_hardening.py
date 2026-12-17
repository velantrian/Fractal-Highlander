"""Audience cross-check must stay linear (2026-12-17 speed probe).

The pairwise loop recomputed both identity keys per pair: at the
legal audience cap (1000 allowed + 1000 observed) one MemoryFact
took ~6.7 s, so the recipient gate itself broke the fast-answer
path. The linear index must refuse exactly the same twins.
"""
import random
import time

import pytest

from core.access_gate import (MemoryFact, _check_audience_cross,
                              _identity_key, gate_metadata_seal)


def _pairwise_refuses(allowed, observed):
    return any(a != b and _identity_key(a) == _identity_key(b)
               for a in allowed for b in observed)


def test_cross_check_matches_pairwise_reference():
    pool = ["wife", "w1fe", "WIFE", "l1", "I1", "11", "owner",
            "0wner", "alice", "bob", "carol", "O0", "00"]
    rng = random.Random(20261217)
    for _ in range(400):
        allowed = tuple(rng.choice(pool) for _ in range(rng.randrange(5)))
        observed = tuple(rng.choice(pool) for _ in range(rng.randrange(5)))
        try:
            _check_audience_cross(allowed, observed)
            refused = False
        except ValueError:
            refused = True
        assert refused == _pairwise_refuses(allowed, observed), \
            (allowed, observed)


@pytest.mark.parametrize("allowed,observed", [
    (("wife",), ("w1fe",)),
    (("l1",), ("I1",)),
    (("owner", "alice"), ("bob", "0wner")),
    # Exact spelling present beside its twin: still refused.
    (("wife", "w1fe"), ("wife",)),
])
def test_cross_twins_still_refused(allowed, observed):
    with pytest.raises(ValueError):
        _check_audience_cross(allowed, observed)


@pytest.mark.parametrize("allowed,observed", [
    (("wife",), ("wife",)),
    (("alice", "bob"), ("carol", "dave")),
    ((), ("wife",)),
    (("wife",), ()),
])
def test_honest_audiences_still_seal(allowed, observed):
    assert gate_metadata_seal(allowed, observed)


def test_max_audience_construction_is_fast():
    allowed = tuple(f"alpha-{i}" for i in range(1000))
    observed = tuple(f"beta-{i}" for i in range(1000))
    start = time.perf_counter()
    MemoryFact("fact-1", "owner-1", "visible text", allowed, observed)
    # Pairwise loop measured ~6.7 s here; linear index ~36 ms.
    # Generous bound for a loaded sandbox, still far below quadratic.
    assert time.perf_counter() - start < 2.0


def test_max_audience_twin_at_the_end_refused():
    allowed = tuple(f"alpha-{i}" for i in range(1000))
    observed = tuple(f"beta-{i}" for i in range(999)) + ("a1pha-999",)
    with pytest.raises(ValueError):
        MemoryFact("fact-1", "owner-1", "visible text", allowed, observed)
