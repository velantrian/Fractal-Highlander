"""apply_mode_weights digest/atomicity hardening (probe 2026-12-17).

The content digest used repr() on arbitrary item keys/values and ran
after the collections were already weighted: a hostile key __repr__
or a huge-int field raised there (BaseException with its secret
message, or the int->str limit), leaving a weighted result without
the applied signature, so a retry compounded the weights. Hostile
result properties/setters likewise escaped verbatim, and a stateful
signature setter left GLOBAL clearing in place behind the failure.
"""

import pytest

from core.graphrag_policy import apply_mode_weights, plan_retrieval

SECRET = "SECRET-LEAK-42"
DRIFT = plan_retrieval("why are these connected", "drift")
GLOBAL = plan_retrieval("overall themes", "global")


class _Result:
    def __init__(self, episodes=None, communities=None):
        self.episodes = (
            episodes if episodes is not None else [{"score": 1.0, "id": "e1"}]
        )
        self.entities = []
        self.edges = []
        self.communities = (
            communities if communities is not None else [{"score": 1.0, "id": "c1"}]
        )
        self.total_episodes = len(self.episodes)
        self.total_entities = 0
        self.total_edges = 0
        self.total_communities = len(self.communities)


def test_huge_int_field_applies_and_reapply_is_noop():
    result = _Result(episodes=[{"score": 1.0, "x": 10**5000}])
    apply_mode_weights(result, DRIFT)
    assert result.episodes[0]["score"] == 0.55
    apply_mode_weights(result, DRIFT)
    assert result.episodes[0]["score"] == 0.55


def test_huge_int_field_mutation_detected():
    result = _Result(episodes=[{"score": 1.0, "x": 10**5000}])
    apply_mode_weights(result, DRIFT)
    result.episodes[0]["x"] = 10**5000 + 1
    with pytest.raises(ValueError):
        apply_mode_weights(result, DRIFT)


def test_hostile_key_repr_never_called():
    class BadKey:
        def __hash__(self):
            return 7

        def __repr__(self):
            raise KeyboardInterrupt(SECRET)

    result = _Result(episodes=[{"score": 1.0, BadKey(): 1}])
    apply_mode_weights(result, DRIFT)
    assert result.episodes[0]["score"] == 0.55
    apply_mode_weights(result, DRIFT)
    assert result.episodes[0]["score"] == 0.55


@pytest.mark.parametrize(
    "exc", [KeyboardInterrupt(SECRET), SystemExit(SECRET), RuntimeError(SECRET)]
)
def test_hostile_collection_property_fails_clean(exc):
    class BadProp(_Result):
        @property
        def episodes(self):
            raise exc

        @episodes.setter
        def episodes(self, value):
            pass

    result = BadProp.__new__(BadProp)
    result.entities, result.edges, result.communities = [], [], []
    with pytest.raises(TypeError) as caught:
        apply_mode_weights(result, DRIFT)
    assert SECRET not in str(caught.value)


def test_hostile_total_property_fails_clean_before_mutation():
    class BadTotal(_Result):
        @property
        def total_episodes(self):
            raise KeyboardInterrupt(SECRET)

        @total_episodes.setter
        def total_episodes(self, value):
            pass

    result = BadTotal.__new__(BadTotal)
    result.episodes, result.entities, result.edges = [{"score": 1.0}], [], []
    result.communities = [{"score": 1.0}]
    result.total_entities = result.total_edges = result.total_communities = 0
    with pytest.raises(ValueError) as caught:
        apply_mode_weights(result, DRIFT)
    assert SECRET not in str(caught.value)
    assert result.episodes[0]["score"] == 1.0


def test_stateful_signature_setter_rolls_back_global_clearing():
    class StatefulSig(_Result):
        def __setattr__(self, name, value):
            if name == "_graphrag_weights_applied":
                writes = self.__dict__.get("_sig_writes", 0) + 1
                object.__setattr__(self, "_sig_writes", writes)
                if writes >= 2:
                    raise KeyboardInterrupt(SECRET)
            object.__setattr__(self, name, value)

    result = StatefulSig()
    with pytest.raises(TypeError) as caught:
        apply_mode_weights(result, GLOBAL)
    assert SECRET not in str(caught.value)
    assert result.episodes == [{"score": 1.0, "id": "e1"}]
    assert result.communities == [{"score": 1.0, "id": "c1"}]
    assert result.total_episodes == 1
    assert result.total_communities == 1


def test_stateful_totals_setter_rolls_back_weighting():
    class StatefulTotals(_Result):
        def __setattr__(self, name, value):
            if name == "total_communities":
                writes = self.__dict__.get("_total_writes", 0) + 1
                object.__setattr__(self, "_total_writes", writes)
                if writes >= 3:  # init + preflight pass, final write raises
                    raise SystemExit(SECRET)
            object.__setattr__(self, name, value)

    result = StatefulTotals()
    with pytest.raises(TypeError) as caught:
        apply_mode_weights(result, DRIFT)
    assert SECRET not in str(caught.value)
    assert result.episodes[0]["score"] == 1.0
    assert result.communities[0]["score"] == 1.0


def test_honest_controls_unchanged():
    result = _Result()
    apply_mode_weights(result, DRIFT)
    assert result.episodes[0]["score"] == 0.55
    assert result.communities[0]["score"] == 0.45
    apply_mode_weights(result, DRIFT)
    assert result.episodes[0]["score"] == 0.55

    glob = _Result()
    apply_mode_weights(glob, GLOBAL)
    assert glob.episodes == []
    assert glob.communities[0]["score"] == 1.0
    assert glob.total_episodes == 0
