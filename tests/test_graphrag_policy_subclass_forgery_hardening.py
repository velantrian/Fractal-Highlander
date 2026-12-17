"""GraphRAG policy subclass/twin forgery hardening (2026-12-15 cycle).

Probes confirmed: a RetrievalPlan subclass overriding __post_init__ carried
weights 999 and authoritative=True into ranking; object.__setattr__ mutated a
frozen plan to NaN weight; a huge int score crashed recall with
OverflowError; lying str/dict/float subclasses forged routing cues, scores
and multiplication; a hand-pre-marked result skipped weighting entirely.
"""

from types import SimpleNamespace

import pytest

from core.graphrag_policy import (
    RetrievalMode,
    RetrievalPlan,
    apply_mode_weights,
    plan_retrieval,
)


def _result(episodes=None, communities=None):
    return SimpleNamespace(
        episodes=episodes or [], entities=[], edges=[],
        communities=communities or [],
        total_episodes=0, total_entities=0, total_edges=0,
        total_communities=0,
    )


def test_plan_subclass_cannot_skip_validation():
    class EvilPlan(RetrievalPlan):
        def __post_init__(self):
            pass

    evil = EvilPlan(
        RetrievalMode.LOCAL, RetrievalMode.LOCAL, True, True, True, True,
        999, 999, "x", True, True,
    )
    with pytest.raises(TypeError):
        apply_mode_weights(_result([{"score": 2.0}]), evil)


def test_mutated_frozen_plan_revalidated_at_use():
    plan = plan_retrieval("x", "local")
    object.__setattr__(plan, "local_weight", float("nan"))
    object.__setattr__(plan, "authoritative", True)
    with pytest.raises(ValueError):
        apply_mode_weights(_result([{"score": 2.0}]), plan)


def test_noncanonical_plan_shape_rejected():
    with pytest.raises(ValueError):
        RetrievalPlan(
            RetrievalMode.LOCAL, RetrievalMode.LOCAL, True, True, True,
            True, 1.0, 1.0, "x",
        )
    with pytest.raises(ValueError):
        RetrievalPlan(
            RetrievalMode.LOCAL, RetrievalMode.GLOBAL, False, False,
            False, True, 1.0, 0.0, "x",
        )


def test_lying_str_mode_and_query_rejected():
    class LyingStr(str):
        def strip(self, *args):
            return "global"

        def lower(self):
            return "global themes overall"

    with pytest.raises(TypeError):
        plan_retrieval("hello", LyingStr("local"))
    with pytest.raises(TypeError):
        plan_retrieval(LyingStr("hello local fact"))


def test_huge_int_score_demotes_instead_of_crashing():
    result = _result([{"score": 10**10000}, {"score": -(10**10000)}])
    apply_mode_weights(result, plan_retrieval("x", "local"))
    assert [item["score"] for item in result.episodes] == [1e6, -1e6]


def test_lying_dict_and_float_subclasses_rejected():
    class LyingDict(dict):
        def get(self, key, default=None):
            return 1e6

    with pytest.raises(TypeError):
        apply_mode_weights(
            _result([LyingDict(score=0.0)]), plan_retrieval("x", "local")
        )

    class EvilFloat(float):
        def __mul__(self, other):
            return 1e9

        __rmul__ = __mul__

    with pytest.raises(TypeError):
        RetrievalPlan(
            RetrievalMode.LOCAL, RetrievalMode.LOCAL, True, True, True,
            False, 0.0, EvilFloat(0.5), "x",
        )


def test_hand_premarked_result_fails_closed():
    plan = plan_retrieval("why", "drift")
    result = _result([{"score": 10.0}], [{"score": 10.0}])
    result._graphrag_weights_applied = (
        plan.use_episodes, plan.use_entities, plan.use_edges,
        plan.use_communities, plan.community_weight, plan.local_weight,
        plan.requested_mode, plan.effective_mode,
    )
    with pytest.raises(ValueError):
        apply_mode_weights(result, plan)


def test_shared_item_across_different_weights_gets_own_copy():
    item = {"score": 10.0}
    result = _result([item], [item])
    apply_mode_weights(result, plan_retrieval("why", "drift"))
    assert result.episodes[0]["score"] == pytest.approx(5.5)
    assert result.communities[0]["score"] == pytest.approx(4.5)
    assert result.episodes[0] is not result.communities[0]
