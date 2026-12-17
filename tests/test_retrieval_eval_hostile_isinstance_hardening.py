"""Hostile __class__/iterator must not leak raw errors (2026-12-17).

Probe before fix: HOLES=35/38 -- a __class__ property raising
RuntimeError/KeyboardInterrupt/SystemExit with a secret escaped
verbatim from every EvalCase field, collections, evaluate_case and
evaluate_suite; hostile __iter__/__next__ likewise. After fix every
site refuses with a clean ValueError; honest paths unchanged.
"""

import pytest

from core.graphrag_policy import RetrievalMode
from eval.retrieval_eval import EvalCase, evaluate_case, evaluate_suite

SECRET = "SECRET-LEAK-0735"
EXC = [RuntimeError, KeyboardInterrupt, SystemExit]


def hostile(exc_type):
    class H:
        @property
        def __class__(self):
            raise exc_type(SECRET)

    return H()


def assert_clean(fn):
    with pytest.raises(ValueError) as caught:
        fn()
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", EXC)
@pytest.mark.parametrize(
    "make",
    [
        lambda h: EvalCase(h, "q?", RetrievalMode.LOCAL, ("episodes",)),
        lambda h: EvalCase("c1", h, RetrievalMode.LOCAL, ("episodes",)),
        lambda h: EvalCase("c1", "q?", h, ("episodes",)),
        lambda h: EvalCase("c1", "q?", RetrievalMode.LOCAL, h),
        lambda h: EvalCase("c1", "q?", RetrievalMode.LOCAL, (h,)),
        lambda h: EvalCase("c1", "q?", RetrievalMode.LOCAL, ("episodes",), h),
        lambda h: evaluate_case(h),
        lambda h: evaluate_suite(h),
        lambda h: evaluate_suite([h]),
    ],
)
def test_hostile_class_refused_cleanly(exc, make):
    assert_clean(lambda: make(hostile(exc)))


@pytest.mark.parametrize("exc", EXC)
def test_hostile_requested_mode_refused_cleanly(exc):
    case = EvalCase("c1", "What did I decide?", RetrievalMode.LOCAL, ("episodes",))
    assert_clean(lambda: evaluate_case(case, hostile(exc)))


@pytest.mark.parametrize("exc", EXC + [ValueError])
def test_hostile_iterator_refused_cleanly(exc):
    class BadIter:
        def __iter__(self):
            raise exc(SECRET)

    class BadNext:
        def __iter__(self):
            return self

        def __next__(self):
            raise exc(SECRET)

    assert_clean(lambda: evaluate_suite(BadIter()))
    assert_clean(lambda: evaluate_suite(BadNext()))


def test_honest_paths_unchanged():
    result = evaluate_suite()
    assert result["case_count"] == 6
    assert result["routing_accuracy"] == 1.0
    assert result["mean_shape_score"] == 1.0
    with pytest.raises(ValueError, match="at most 1000"):
        evaluate_suite([result] * 1001)
