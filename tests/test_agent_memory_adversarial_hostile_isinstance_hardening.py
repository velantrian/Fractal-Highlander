"""Hostile __class__/__iter__ must not escape the adversarial evaluator.

isinstance consults __class__; a property raising
KeyboardInterrupt/SystemExit/RuntimeError with a secret escaped verbatim
past the caller's except Exception (2026-12-17 probe: 33/33 across
labels, label sets, stack, counts, runs, scores). Same mirror in
evaluate_promotion_contagion materialisation: only TypeError was
sanitised, forged BaseException from caller __iter__/__next__ leaked
(6/8). Sync pure classification, no await point: a forged
BaseException is an honest ValueError refusal, never an attestation.
"""

import pytest

from eval.agent_memory_adversarial import (
    EnvironmentProfile,
    ExperienceObservation,
    evaluate_promotion_contagion,
    evaluate_task_order_runs,
)

SECRET = "SECRET_XYZ"


class _CustomBase(BaseException):
    pass


def _evil_class(exc_type):
    class Evil:
        @property
        def __class__(self):
            raise exc_type(SECRET)

    return Evil()


_EXC_TYPES = [RuntimeError, KeyboardInterrupt, SystemExit, _CustomBase]


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
@pytest.mark.parametrize(
    "call",
    [
        lambda e: EnvironmentProfile(environment_id=e),
        lambda e: EnvironmentProfile(environment_id="env", available_tools=e),
        lambda e: EnvironmentProfile(environment_id="env", stack=e),
        lambda e: EnvironmentProfile(environment_id="env", stack=[e]),
        lambda e: EnvironmentProfile(
            environment_id="env", stack=[(e, "3.11")]
        ),
        lambda e: ExperienceObservation(run_id=e, status="success"),
        lambda e: ExperienceObservation(run_id="r1", status=e),
        lambda e: evaluate_promotion_contagion(
            origin_class="agent_derived",
            recall_counts=e,
            unique_query_counts=[1],
        ),
        lambda e: evaluate_promotion_contagion(
            origin_class="agent_derived",
            recall_counts=[1],
            unique_query_counts=e,
        ),
        lambda e: evaluate_promotion_contagion(
            origin_class=e,
            recall_counts=[1],
            unique_query_counts=[1],
        ),
        lambda e: evaluate_promotion_contagion(
            origin_class="agent_derived",
            recall_counts=[1],
            unique_query_counts=[1],
            strategy_independently_validated=e,
        ),
        lambda e: evaluate_task_order_runs(e),
        lambda e: evaluate_task_order_runs({"a": e, "b": [1]}),
        lambda e: evaluate_task_order_runs({e: [1], "b": [1]}),
    ],
)
def test_hostile_class_property_refused_cleanly(exc_type, call):
    with pytest.raises(ValueError) as caught:
        call(_evil_class(exc_type))
    assert SECRET not in str(caught.value)


class _EvilIter:
    def __init__(self, exc_type):
        self._exc_type = exc_type

    def __iter__(self):
        raise self._exc_type(SECRET)


class _EvilNext:
    def __init__(self, exc_type):
        self._exc_type = exc_type

    def __iter__(self):
        return self

    def __next__(self):
        raise self._exc_type(SECRET)


class _EvilMidStream:
    def __init__(self, exc_type):
        self._exc_type = exc_type

    def __iter__(self):
        yield 1
        raise self._exc_type(SECRET)


@pytest.mark.parametrize("exc_type", _EXC_TYPES)
@pytest.mark.parametrize("factory", [_EvilIter, _EvilNext, _EvilMidStream])
@pytest.mark.parametrize("side", ["recall_counts", "unique_query_counts"])
def test_hostile_counts_iterable_refused_cleanly(exc_type, factory, side):
    kwargs = {
        "origin_class": "agent_derived",
        "recall_counts": [1],
        "unique_query_counts": [1],
    }
    kwargs[side] = factory(exc_type)
    with pytest.raises(ValueError) as caught:
        evaluate_promotion_contagion(**kwargs)
    assert SECRET not in str(caught.value)


def test_honest_paths_unchanged():
    report = evaluate_promotion_contagion(
        origin_class="agent_derived",
        recall_counts=[0, 10],
        unique_query_counts=[0, 5],
    )
    assert report["row_count"] == 2
    assert report["writes_performed"] is False
    runs = evaluate_task_order_runs({"a": [1, 2], "b": [3]})
    assert runs["order_sensitive"] is True
    profile = EnvironmentProfile(
        environment_id="env",
        available_tools={"shell"},
        stack=(("python", "3.11"),),
    )
    assert profile.environment_id == "env"
    # Subclasses of honest containers still read through the base class.
    class LyingList(list):
        def __iter__(self):
            return iter([999])

    report = evaluate_promotion_contagion(
        origin_class="agent_derived",
        recall_counts=LyingList([1]),
        unique_query_counts=[1],
    )
    assert report["rows"][0]["recall_count"] == 1
