"""Route solver must stay a bounded background check (2026-12-16).

Parallel arcs multiplied the vertex-simple enumeration: six copies
of every arc of a 9-vertex digraph (432 arcs, inside the 500 cap)
hung verify_with_derivation past 25s.  Dominated parallel arcs are
now pruned to the Pareto frontier per vertex pair, and the
enumeration itself is budgeted -- past the budget the solver
abstains UNKNOWN instead of hanging.  A dearer-but-lighter arc must
survive pruning: the resource cap may need it.
"""
import itertools
import json
import time

from core.adaptive_answer import AnswerStatus
from core.derivation_verifier import verify_with_derivation

_VERTS = [chr(65 + i) for i in range(9)]
_CLAIM = ('`{"cost": 1, "paths": ["A>I"]}`\n'
          '`{"cost": 1, "paths": ["A>I"]}`')


def _evidence(arcs, cap=1_000_000):
    head = (f"Directed network with vertices {json.dumps(_VERTS)}. "
            f"Source A, target I, require checkpoints [] in any order, "
            f"resource sum at most {cap}, and no additional "
            f"forbidden vertex.")
    return head + "\n" + "\n".join(f"- {json.dumps(a)}" for a in arcs)


def test_parallel_arc_copies_do_not_hang_and_still_confirm():
    arcs = [[a, b, 1 + k, 1]
            for a, b in itertools.permutations(_VERTS, 2)
            for k in range(6)]
    assert len(arcs) == 432
    start = time.monotonic()
    result = verify_with_derivation(_CLAIM, _evidence(arcs))
    assert time.monotonic() - start < 5
    assert result.status is AnswerStatus.CONFIRMED
    assert result.method == "structured_route"


def test_exact_duplicate_arcs_confirm():
    arcs = [["A", "I", 1, 1]] * 50
    result = verify_with_derivation(_CLAIM, _evidence(arcs))
    assert result.status is AnswerStatus.CONFIRMED


def test_dearer_but_lighter_arc_survives_pruning():
    # Unconstrained optimum is the cheap heavy arc; under the
    # resource cap only the dearer light arc is admissible.
    arcs = [["A", "I", 5, 100], ["A", "I", 9, 1]]
    claim = ('`{"cost": 5, "paths": ["A>I"]}`\n'
             '`{"cost": 9, "paths": ["A>I"]}`')
    result = verify_with_derivation(claim, _evidence(arcs, cap=50))
    assert result.status is AnswerStatus.CONFIRMED
    assert result.computed_value == "9"


def test_dominated_arc_does_not_invent_a_cheaper_optimum():
    arcs = [["A", "I", 5, 1], ["A", "I", 9, 9], ["A", "B", 1, 1],
            ["B", "I", 1, 1]]
    claim = ('`{"cost": 2, "paths": ["A>B>I"]}`\n'
             '`{"cost": 2, "paths": ["A>B>I"]}`')
    result = verify_with_derivation(claim, _evidence(arcs))
    assert result.status is AnswerStatus.CONFIRMED
    assert result.computed_value == "2"


def test_wide_pareto_chain_abstains_fast_instead_of_hanging():
    # Every hop offers 60 Pareto arcs (cost up, resource down):
    # 60**8 combinations.  The budget must cut this to UNKNOWN.
    arcs = [[_VERTS[i], _VERTS[i + 1], k, 60 - k]
            for i in range(8) for k in range(60)]
    start = time.monotonic()
    result = verify_with_derivation(_CLAIM, _evidence(arcs))
    assert time.monotonic() - start < 5
    assert result.status is AnswerStatus.UNKNOWN


def test_plain_complete_digraph_still_confirms():
    arcs = [[a, b, 10, 1] for a, b in itertools.permutations(_VERTS, 2)]
    arcs.append(["A", "I", 1, 1])
    start = time.monotonic()
    result = verify_with_derivation(_CLAIM, _evidence(arcs))
    assert time.monotonic() - start < 5
    assert result.status is AnswerStatus.CONFIRMED
