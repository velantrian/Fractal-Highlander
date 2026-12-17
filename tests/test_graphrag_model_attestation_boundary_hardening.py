"""Attestation must bind content; +/-~ must not silently drop reasoning.

Страж 2026-12-16 ~21:22 CET, confirmed by probe:
1. apply_mode_weights signature bound only the plan: mutating the result
   after an honest GLOBAL application and re-applying the same plan was a
   no-op, so injected local episodes survived a plan that clears them.
2. A slotted/frozen result silently lost the signature (setattr swallowed),
   so a second application compounded the weights despite the docstring
   promising a no-op.
3. is_reasoning_model treated honest "+" / "~" as neither separator nor
   boundary: "gpt-5+terra", "o3+mini", "~gpt-5" silently lost reasoning
   handling, while "gpt-5:free" kept it and "gpt-5-" refused loudly.
"""

import pytest

from core.graphrag_policy import RetrievalMode, apply_mode_weights, plan_retrieval
from core.model_policy import is_reasoning_model


class _Result:
    def __init__(self):
        self.episodes = [{"score": 1.0, "id": "ep1"}]
        self.entities = [{"score": 1.0, "id": "en1"}]
        self.edges = []
        self.communities = [{"score": 1.0, "id": "c1"}]
        self.total_episodes = self.total_entities = 1
        self.total_edges = 0
        self.total_communities = 1


def _global():
    return plan_retrieval("обзор всех тем", RetrievalMode.GLOBAL)


def _drift():
    return plan_retrieval("почему связано", RetrievalMode.DRIFT)


def test_injected_episode_after_global_reapply_refused():
    result = _Result()
    plan = _global()
    apply_mode_weights(result, plan)
    assert result.episodes == []
    result.episodes.append({"score": 999.0, "id": "injected-after"})
    with pytest.raises(ValueError):
        apply_mode_weights(result, plan)


def test_score_tamper_after_apply_reapply_refused():
    result = _Result()
    plan = _drift()
    apply_mode_weights(result, plan)
    result.episodes[0]["score"] = 999.0
    with pytest.raises(ValueError):
        apply_mode_weights(result, plan)


def test_text_tamper_same_dict_reapply_refused():
    result = _Result()
    plan = _drift()
    apply_mode_weights(result, plan)
    result.communities[0]["id"] = "forged"
    with pytest.raises(ValueError):
        apply_mode_weights(result, plan)


def test_removal_after_apply_reapply_refused():
    result = _Result()
    plan = _drift()
    apply_mode_weights(result, plan)
    result.communities.clear()
    with pytest.raises(ValueError):
        apply_mode_weights(result, plan)


def test_honest_reapply_same_plan_still_noop():
    result = _Result()
    plan = _drift()
    apply_mode_weights(result, plan)
    scores = (result.episodes[0]["score"], result.communities[0]["score"])
    apply_mode_weights(result, plan)
    assert (result.episodes[0]["score"],
            result.communities[0]["score"]) == scores


class _Slotted:
    __slots__ = ("episodes", "entities", "edges", "communities",
                 "total_episodes", "total_entities", "total_edges",
                 "total_communities")

    def __init__(self):
        self.episodes = [{"score": 1.0}]
        self.entities = []
        self.edges = []
        self.communities = [{"score": 1.0}]
        self.total_episodes = self.total_communities = 1
        self.total_entities = self.total_edges = 0


def test_slotted_result_refused_whole_not_half_weighted():
    result = _Slotted()
    with pytest.raises(TypeError):
        apply_mode_weights(result, _drift())
    # Nothing mutated: no silent single application without attestation.
    assert result.episodes[0]["score"] == 1.0
    assert result.communities[0]["score"] == 1.0
    assert result.total_episodes == 1


def test_signature_rejecting_result_refused_whole():
    class _RejectsSignature(_Result):
        def __setattr__(self, name, value):
            if name == "_graphrag_weights_applied":
                raise AttributeError(name)
            super().__setattr__(name, value)

    result = _RejectsSignature()
    with pytest.raises(TypeError):
        apply_mode_weights(result, _drift())
    assert result.episodes[0]["score"] == 1.0
    assert result.communities[0]["score"] == 1.0


@pytest.mark.parametrize("model", [
    "gpt-5+terra", "gpt-5~terra", "~gpt-5", "+gpt-5", "o3+mini",
    "gpt-5+", "gpt-5~", "openai+gpt-5", "~openai/gpt-5", "gpt-5",
    "gpt-5:free",
])
def test_plus_tilde_reasoning_boundary_kept(model):
    assert is_reasoning_model(model) is True


@pytest.mark.parametrize("model", ["command-r+", "command-r", "gpt-50+terra"])
def test_plus_tilde_non_reasoning_stays_false(model):
    assert is_reasoning_model(model) is False


@pytest.mark.parametrize("model", ["gpt-5++terra", "~~gpt-5", "gpt-5~~terra"])
def test_doubled_plus_tilde_refused_loudly(model):
    with pytest.raises(ValueError):
        is_reasoning_model(model)
