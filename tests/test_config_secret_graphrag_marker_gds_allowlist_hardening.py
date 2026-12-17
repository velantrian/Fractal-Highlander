"""Страж 2026-12-16 16:16: config secret leak, graphrag Eq-marker
forgery, GDS denylist bypass (apoc/dbms procedures planned read-side)."""
import pytest
from pydantic import SecretStr, ValidationError

from core.config import (
    AppSettings, CacheSettings, Config, DatabaseSettings, LLMSettings,
    MemorySettings,
)
from core.derived_graph import plan_gds_analysis
import core.graphrag_policy as graphrag
from core.graphrag_policy import RetrievalMode, apply_mode_weights, plan_retrieval
from core.types import SearchResult

PW = "SECRET_PW_123"
KEY = "SECRET_KEY_123"


# --- 1. config secrets must not leak through repr/str/dump/errors ---

def test_secret_fields_are_masked_everywhere():
    db = DatabaseSettings(NEO4J_PASSWORD=PW)
    llm = LLMSettings(OPENAI_API_KEY=KEY)
    for settings, secret in ((db, PW), (llm, KEY)):
        assert secret not in repr(settings)
        assert secret not in str(settings)
        assert secret not in repr(settings.model_dump())
        assert secret not in settings.model_dump_json()
    # The value is still available to the one legitimate consumer path.
    assert isinstance(db.neo4j_password, SecretStr)
    assert isinstance(llm.openai_api_key, SecretStr)
    assert db.neo4j_password.get_secret_value() == PW
    assert llm.openai_api_key.get_secret_value() == KEY
    assert bool(db.neo4j_password) and not bool(
        DatabaseSettings(NEO4J_PASSWORD="").neo4j_password)


def test_secret_validation_error_does_not_echo_input():
    for make in (
        lambda: LLMSettings(OPENAI_API_KEY=KEY + "\u202e"),
        lambda: DatabaseSettings(NEO4J_PASSWORD=PW + "\u202e"),
        lambda: LLMSettings(OPENAI_API_KEY=KEY + "x" * 5000),
    ):
        with pytest.raises(ValidationError) as excinfo:
            make()
        assert KEY not in str(excinfo.value)
        assert PW not in str(excinfo.value)
        assert KEY not in repr(excinfo.value.errors())
        assert PW not in repr(excinfo.value.errors())


def test_validate_presence_and_mutated_secret_without_leak():
    c = Config.__new__(Config)
    c.db = DatabaseSettings(neo4j_password=PW)
    c.llm = LLMSettings(openai_api_key=KEY)
    c.cache = CacheSettings()
    c.memory = MemorySettings()
    c.app = AppSettings()
    assert c.validate() == []
    c.llm.openai_api_key = KEY + "\u202e"  # mutated after construction
    errors = c.validate()
    assert errors
    assert not any(KEY in e or PW in e for e in errors)
    c.llm.openai_api_key = SecretStr("")
    assert any("OPENAI_API_KEY is required" in e for e in c.validate())


# --- 2. graphrag applied-marker must not trust a foreign __eq__ ---

class _EqAlways:
    def __eq__(self, other):
        return True

    __hash__ = object.__hash__


def _result():
    return SearchResult(
        episodes=[{"uuid": "e1", "score": 10.0}],
        entities=[{"uuid": "n1", "score": 10.0}],
        edges=[{"uuid": "r1", "score": 10.0}],
        communities=[{"uuid": "c1", "score": 10.0}],
    )


def test_forged_eq_marker_does_not_skip_global_clearing():
    plan = plan_retrieval("overall themes", RetrievalMode.GLOBAL)
    result = _result()
    setattr(result, graphrag._APPLIED_ATTR, _EqAlways())
    with pytest.raises(ValueError):
        apply_mode_weights(result, plan)


def test_forged_tuple_marker_with_eq_elements_refused():
    plan = plan_retrieval("overall themes", RetrievalMode.GLOBAL)
    result = _result()
    # Even a tuple shaped like the signature, with Eq elements (and even
    # the real token), must not attest: element types are checked strictly.
    forged = (graphrag._APPLIED_TOKEN,) + tuple(
        _EqAlways() for _ in range(7))
    setattr(result, graphrag._APPLIED_ATTR, forged)
    with pytest.raises(ValueError):
        apply_mode_weights(result, plan)


def test_honest_double_apply_still_noop_and_different_plan_refused():
    plan = plan_retrieval("overall themes", RetrievalMode.GLOBAL)
    result = apply_mode_weights(_result(), plan)
    assert result.episodes == [] and result.communities[0]["score"] == 10.0
    again = apply_mode_weights(result, plan)  # same plan: no compounding
    assert again.communities[0]["score"] == 10.0
    with pytest.raises(ValueError):
        apply_mode_weights(result, plan_retrieval("one note", RetrievalMode.LOCAL))


# --- 3. GDS planner: allowlist, only gds.* read procedures ---

@pytest.mark.parametrize("algorithm", [
    "apoc.periodic.iterate", "apoc.periodic.commit",
    "apoc.refactor.cloneNodes", "apoc.nodes.delete", "apoc.cypher.doIt",
    "dbms.killQuery", "db.createLabel", "db.index.fulltext.queryNodes",
    "gdsx.pageRank", "xgds.pageRank", "GDS.pageRank",
    "louvain", "pagerank", "shortest-path", "page.rank",
    "gds", "gds.", ".gds.pageRank",
])
def test_non_gds_procedure_refused(algorithm):
    with pytest.raises(ValueError):
        plan_gds_analysis(algorithm=algorithm)


@pytest.mark.parametrize("algorithm", [
    "gds.graph.drop", "gds.pageRank.write", "gds.graph.project",
    "gds.model.store", "gds.alpha.graph.generate", "gds.graph.export.csv",
    "gds.pageRankWrite", "gds.graph.removeNodeProperties",
])
def test_gds_write_procedure_still_refused(algorithm):
    with pytest.raises(ValueError):
        plan_gds_analysis(algorithm=algorithm)


@pytest.mark.parametrize("algorithm", [
    "gds.pageRank", "gds.pageRank.stream", "gds.louvain",
    "gds.graph.exists", "gds.graph.list", "gds.nodeSimilarity",
    "gds.alpha.shortestPath.stream",
])
def test_gds_read_procedure_kept(algorithm):
    plan = plan_gds_analysis(algorithm=algorithm)
    assert plan["algorithm"] == algorithm
    assert plan["writes_performed"] is False
