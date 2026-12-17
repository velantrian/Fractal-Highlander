"""Hostile __class__ must not escape memory_lifecycle with its secret.

isinstance consults __class__; a property raising
KeyboardInterrupt/SystemExit/custom BaseException leaked verbatim at
every unwrapped site (2026-12-17 probe 36/36). A stateful __class__
attesting str/int/dict/list first must also fail as the documented
clean refusal, and one malformed candidate must never sink the plan.
"""
import pytest

from core.memory_lifecycle import (
    PromotionSignals, explain_promotion, plan_consolidation, should_recall,
)

SECRET = "SECRET-XYZ"


class _Boom(BaseException):
    pass


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


def _stateful(cls, ok=1):
    class H:
        def __init__(self):
            self.n = 0

        @property
        def __class__(self):
            self.n += 1
            if self.n <= ok:
                return cls
            raise KeyboardInterrupt(SECRET)
    return H()


EXCS = [RuntimeError, KeyboardInterrupt, SystemExit, _Boom]


@pytest.mark.parametrize("exc", EXCS)
def test_should_recall_hostile_query_and_mode(exc):
    with pytest.raises(TypeError, match="query must be a string"):
        should_recall(_hostile(exc))
    with pytest.raises(ValueError, match="invalid recall mode"):
        should_recall("hello friend", _hostile(exc))


@pytest.mark.parametrize("exc", EXCS)
def test_explain_promotion_hostile_inputs(exc):
    with pytest.raises(ValueError, match="invalid origin_class"):
        explain_promotion(PromotionSignals(), origin_class=_hostile(exc))
    with pytest.raises(ValueError, match="recall_count"):
        explain_promotion(PromotionSignals(), recall_count=_hostile(exc))
    with pytest.raises(ValueError, match="unique_queries"):
        explain_promotion(PromotionSignals(), unique_queries=_hostile(exc))
    signals = PromotionSignals()
    object.__setattr__(signals, "relevance", _hostile(exc))
    with pytest.raises(ValueError, match="finite number"):
        signals.normalized()


@pytest.mark.parametrize("exc", EXCS)
def test_plan_hostile_candidates_item_uuid(exc):
    with pytest.raises(ValueError, match="candidates iterable failed"):
        plan_consolidation(_hostile(exc))
    for bad in (_hostile(exc), {"uuid": _hostile(exc)}):
        plan = plan_consolidation([bad])
        assert plan["candidates"][0]["explanation"]["decision"] == "KEEP_EPISODIC"
        assert SECRET not in str(plan)


@pytest.mark.parametrize("ok", [1, 2, 3])
def test_stateful_class_clean_refusals(ok):
    with pytest.raises(TypeError, match="query must be a string"):
        should_recall(_stateful(str, ok))
    with pytest.raises(ValueError, match="invalid recall mode"):
        should_recall("hello friend", _stateful(str, ok))
    with pytest.raises(ValueError, match="recall_count"):
        explain_promotion(PromotionSignals(), recall_count=_stateful(int, ok))
    with pytest.raises(ValueError, match="candidates iterable failed"):
        plan_consolidation(_stateful(list, ok))
    signals = PromotionSignals()
    object.__setattr__(signals, "relevance", _stateful(float, ok))
    with pytest.raises(ValueError, match="finite number"):
        signals.normalized()


@pytest.mark.parametrize("ok", [1, 2, 3])
def test_stateful_candidate_never_sinks_plan(ok):
    for bad in (_stateful(dict, ok), {"uuid": _stateful(str, ok)},
                {"uuid": "acc1", "signals": _stateful(dict, ok)}):
        plan = plan_consolidation([bad, {"uuid": "acc2"}])
        assert plan["candidate_count"] == 2
        assert SECRET not in str(plan)


def test_honest_behaviour_unchanged():
    assert should_recall("привет")[0] is False
    assert should_recall("помнишь наш проект?")[0] is True
    assert should_recall("anything", "off") == (False, "recall mode is off")
    plan = plan_consolidation([{"uuid": "acc1"}])
    assert plan["candidates"][0]["uuid"] == "acc1"
    result = explain_promotion(
        PromotionSignals(relevance=1.0, frequency=1.0, query_diversity=1.0,
                         recency=1.0, consolidation=1.0,
                         conceptual_richness=1.0),
        recall_count=9, unique_queries=9)
    assert result["decision"] == "PROMOTE_CANDIDATE"
