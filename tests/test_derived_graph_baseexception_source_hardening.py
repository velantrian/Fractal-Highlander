"""BaseException mirror on derived_graph source iterators (2026-12-17).

A hostile ``__iter__`` raising ValueError/RuntimeError leaked its raw
text (only TypeError was converted), and KeyboardInterrupt/SystemExit
from ``__iter__`` or mid-stream ``__next__`` escaped verbatim with
their message across the lineage/topology surfaces (probe 13 holes).
Both sync surfaces fail closed to a clean ValueError; GeneratorExit
from close() still propagates as itself.
"""

import pytest

from core.derived_graph import (
    _safe_iterator,
    build_evidence_topology,
    build_provenance_lineage,
)

SECRET = "token-SECRET-123"
EXCEPTIONS = [
    KeyboardInterrupt(SECRET),
    SystemExit(SECRET),
    ValueError(SECRET),
    RuntimeError(SECRET),
]


class _BoomIter:
    def __init__(self, exc):
        self.exc = exc

    def __iter__(self):
        raise self.exc


class _BoomNext:
    def __init__(self, exc):
        self.exc = exc

    def __iter__(self):
        return self

    def __next__(self):
        raise self.exc


class _YieldThenBoom:
    def __iter__(self):
        yield "ep-1"
        raise KeyboardInterrupt(SECRET)


@pytest.mark.parametrize("exc", EXCEPTIONS)
def test_lineage_iter_failure_is_clean(exc):
    with pytest.raises(ValueError) as caught:
        build_provenance_lineage(
            derived_id="d1", source_episode_ids=_BoomIter(exc),
            activity="a", agent="g",
        )
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCEPTIONS)
def test_lineage_next_failure_is_clean(exc):
    with pytest.raises(ValueError) as caught:
        build_provenance_lineage(
            derived_id="d1", source_episode_ids=_BoomNext(exc),
            activity="a", agent="g",
        )
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXCEPTIONS)
def test_topology_iter_and_next_failures_are_clean(exc):
    with pytest.raises(ValueError) as caught:
        build_evidence_topology(claim_id="c1", relations=_BoomIter(exc))
    assert SECRET not in str(caught.value)
    with pytest.raises(ValueError) as caught:
        build_evidence_topology(claim_id="c1", relations=_BoomNext(exc))
    assert SECRET not in str(caught.value)


def test_mid_stream_keyboard_interrupt_is_clean():
    with pytest.raises(ValueError) as caught:
        build_provenance_lineage(
            derived_id="d1", source_episode_ids=_YieldThenBoom(),
            activity="a", agent="g",
        )
    assert SECRET not in str(caught.value)


def test_generator_exit_from_close_propagates_as_itself():
    stream = _safe_iterator(["ep-1", "ep-2"], "sources")
    assert next(stream) == "ep-1"
    stream.close()  # must not raise ValueError
    with pytest.raises(StopIteration):
        next(stream)


def test_honest_sources_still_work():
    lineage = build_provenance_lineage(
        derived_id="d1", source_episode_ids=["ep-1"], activity="a", agent="g"
    )
    assert lineage["wasDerivedFrom"] == ["ep-1"]
    topology = build_evidence_topology(
        claim_id="c1", relations=[("SUPPORTS", "ep-1")]
    )
    assert topology["edges"] == [{"relation": "SUPPORTS", "target_id": "ep-1"}]
