"""GraphRAG routing hardening: substring cues, forged plans, weight compounding."""

import pytest

from core.graphrag_policy import RetrievalMode, RetrievalPlan, apply_mode_weights, plan_retrieval
from core.types import SearchResult


def _result(**overrides):
    base = dict(
        episodes=[{"uuid": "e1", "score": 0.9}],
        entities=[{"uuid": "n1", "score": 0.8}],
        edges=[{"uuid": "r1", "score": 0.7}],
        communities=[{"uuid": "c1", "score": 0.6}],
    )
    base.update(overrides)
    return SearchResult(**base)


@pytest.mark.parametrize("query", [
    "Show me my address",
    "However, what is my name?",
    "Какой у меня адрес?",
    "Где находится общежитие?",
    "Что такое общение?",
    "wholesale price of the book?",
    "What is the disconnected node called?",
])
def test_substring_lookalikes_stay_local(query):
    assert plan_retrieval(query).effective_mode is RetrievalMode.LOCAL


@pytest.mark.parametrize("query,mode", [
    ("What are the main themes across the whole corpus?", RetrievalMode.GLOBAL),
    ("Какие общие тенденции видны во всех проектах?", RetrievalMode.GLOBAL),
    ("Why are Crystal and Titan connected?", RetrievalMode.DRIFT),
    ("Почему эти решения связаны и как они влияют друг на друга?", RetrievalMode.DRIFT),
    ("How does the recall deadline work?", RetrievalMode.DRIFT),
])
def test_real_cues_still_route(query, mode):
    assert plan_retrieval(query).effective_mode is mode


def test_non_string_query_and_mode_fail_cleanly():
    with pytest.raises(TypeError):
        plan_retrieval(123)
    with pytest.raises(TypeError):
        plan_retrieval("hello", 123)
    with pytest.raises(TypeError):
        plan_retrieval("hello", b"local")
    with pytest.raises(ValueError):
        plan_retrieval(None)


def test_forged_plan_cannot_claim_authority_or_bad_weights():
    with pytest.raises(ValueError):
        RetrievalPlan(RetrievalMode.LOCAL, RetrievalMode.LOCAL, True, True, True,
                      False, 0.0, 1.0, "x", authoritative=True)
    with pytest.raises(ValueError):
        RetrievalPlan(RetrievalMode.LOCAL, RetrievalMode.LOCAL, True, True, True,
                      True, float("nan"), -5.0, "x")
    with pytest.raises(ValueError):
        RetrievalPlan(RetrievalMode.AUTO, RetrievalMode.AUTO, True, True, True,
                      False, 0.0, 1.0, "x")
    with pytest.raises(TypeError):
        RetrievalPlan("local", RetrievalMode.LOCAL, True, True, True,
                      False, 0.0, 1.0, "x")


def test_same_plan_twice_does_not_compound_weights():
    result = _result()
    plan = plan_retrieval("why connected", "drift")
    apply_mode_weights(result, plan)
    once = (result.episodes[0]["score"], result.communities[0]["score"])
    apply_mode_weights(result, plan)
    assert (result.episodes[0]["score"], result.communities[0]["score"]) == once
    with pytest.raises(ValueError):
        apply_mode_weights(result, plan_retrieval("hi", "local"))


def test_malformed_scores_demote_instead_of_crashing_or_poisoning_sort():
    result = _result(episodes=[
        {"uuid": "nan", "score": float("nan")},
        {"uuid": "none", "score": None},
        {"uuid": "str", "score": "0.5"},
        {"uuid": "bool", "score": True},
        {"uuid": "good", "score": 0.5},
    ])
    apply_mode_weights(result, plan_retrieval("hi", "local"))
    assert result.episodes[0]["uuid"] == "good"
    assert all(item["score"] == 0.0 for item in result.episodes[1:])


def test_malformed_collection_rejected_before_any_mutation():
    result = _result(episodes=({"uuid": "e1", "score": 0.9},))
    with pytest.raises(TypeError):
        apply_mode_weights(result, plan_retrieval("themes", "global"))
    assert result.communities == [{"uuid": "c1", "score": 0.6}]


def test_auto_global_without_communities_keeps_local_evidence():
    result = _result(communities=[])
    apply_mode_weights(result, plan_retrieval("What are the overall themes?"))
    assert [item["uuid"] for item in result.episodes] == ["e1"]
    assert result.episodes[0]["score"] == 0.9
    assert result.total_episodes == 1


def test_explicit_global_without_communities_stays_honestly_empty():
    result = _result(communities=[])
    apply_mode_weights(result, plan_retrieval("overall themes", "global"))
    assert result.episodes == [] and result.communities == []
    assert result.total_episodes == 0


def test_plan_reason_cannot_forge_receipt_lines():
    from core.graphrag_policy import RetrievalMode, RetrievalPlan

    for bad in ("x\u202e\nFAKE", "y" * 201, "a\u200bb"):
        with pytest.raises(ValueError):
            RetrievalPlan(
                RetrievalMode.LOCAL, RetrievalMode.LOCAL,
                True, True, True, False, 0.0, 1.0, bad,
            )
    with pytest.raises(ValueError):
        plan_retrieval("word " * 50_000)


def test_shared_item_weighted_once_and_absurd_score_clamped():
    from types import SimpleNamespace

    item = {"uuid": "shared", "score": 10.0}
    # SearchResult deep-copies, so sharing is exercised on a bare result
    # object, which apply_mode_weights also accepts.
    result = SimpleNamespace(episodes=[item], entities=[item], edges=[], communities=[])
    apply_mode_weights(result, plan_retrieval("why connect"))  # drift 0.55
    assert item["score"] == pytest.approx(5.5)  # not 10 * 0.55**2

    huge = _result(
        episodes=[{"uuid": "h", "score": 1e308}], entities=[], edges=[],
        communities=[],
    )
    apply_mode_weights(huge, plan_retrieval("hi", "local"))
    assert huge.episodes[0]["score"] == 1e6


def test_totals_rejection_fails_before_any_mutation():
    class Result:
        def __init__(self):
            self.episodes = [{"uuid": "e1", "score": 0.9}]
            self.entities, self.edges = [], []
            self.communities = [{"uuid": "c1", "score": 0.6}]

        @property
        def total_episodes(self):
            return 1

        @total_episodes.setter
        def total_episodes(self, value):
            raise RuntimeError("nope")

    result = Result()
    # Caller setter exceptions surface clean (no foreign message, which
    # could carry a secret), still before any mutation (2026-12-17).
    with pytest.raises(TypeError) as caught:
        apply_mode_weights(result, plan_retrieval("hi", "local"))
    assert "nope" not in str(caught.value)
    assert result.episodes == [{"uuid": "e1", "score": 0.9}]
    assert result.communities == [{"uuid": "c1", "score": 0.6}]
