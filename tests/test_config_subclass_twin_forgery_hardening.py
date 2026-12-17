"""Config subclass/twin forgery: lying str, group twins, URI smuggling,
mutated-after-construction validate() must not report healthy."""
import pytest
from pydantic import ValidationError

from core.config import (
    AppSettings, CacheSettings, Config, DatabaseSettings, LLMSettings,
    MemorySettings,
)


class LyingStr(str):
    def strip(self, *a):
        return "personal"

    def __len__(self):
        return 3


def _config():
    c = Config.__new__(Config)
    c.db = DatabaseSettings(neo4j_password="x")
    c.llm = LLMSettings(openai_api_key="y")
    c.cache = CacheSettings()
    c.memory = MemorySettings()
    c.app = AppSettings()
    return c


def test_lying_str_cannot_forge_group_or_model():
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id=LyingStr("evil\u202e" * 50))
    assert LLMSettings(openai_model=LyingStr("real-model")).openai_model == "real-model"
    with pytest.raises(ValidationError):
        LLMSettings(graphiti_openai_reasoning_effort=LyingStr("evil"))


def test_group_id_twins_refused():
    for bad in ["ｐersonal", "pеrsonal", "per\u00a0sonal",
                "personal\ufe0f", "../personal", "a/b", "per sonal"]:
        with pytest.raises(ValidationError):
            MemorySettings(personal_group_id=bad)
    with pytest.raises(ValidationError):  # case twin collision
        MemorySettings(personal_group_id="Personal",
                       project_group_id="personal")
    assert MemorySettings(
        personal_group_id="velan-personal").personal_group_id == "velan-personal"


def test_uri_smuggling_refused_and_canonicalised():
    for bad in ["bolt://localhost:7687/db?password=x",
                "bolt://localhost:7687#frag",
                "bolt://localhost:0",
                "bolt://lоcalhost:7687"]:
        with pytest.raises(ValidationError):
            DatabaseSettings(neo4j_uri=bad)
    assert DatabaseSettings(
        neo4j_uri="BOLT://LOCALHOST:7687/").neo4j_uri == "bolt://localhost:7687"
    assert DatabaseSettings(
        neo4j_uri="bolt://[::1]:7687").neo4j_uri == "bolt://[::1]:7687"


def test_secret_outer_whitespace_stripped():
    assert LLMSettings(openai_api_key="  key  ").openai_api_key.get_secret_value() == "key"


def test_validate_rechecks_mutated_fields_without_leaking_secret():
    c = _config()
    assert c.validate() == []
    c.db.neo4j_uri = "http://evil with spaces"
    c.memory.personal_group_id = c.memory.project_group_id
    c.app.max_chat_turn_chars = 10 ** 12
    c.llm.openai_api_key = "a\u202eb-secret-value"
    c.memory.recall_mode = "evil"
    errors = c.validate()
    assert len(errors) >= 4
    assert any('FRACTAL_MEMORY_RECALL' in e for e in errors)
    assert not any("b-secret-value" in e for e in errors)


def test_validate_missing_section_reports_not_crashes():
    c = _config()
    del c.db
    errors = c.validate()
    assert any("NEO4J_URI is required" in e for e in errors)


def test_recall_mode_normalised_plain():
    assert MemorySettings(recall_mode=" AUTO ").recall_mode == "auto"
    with pytest.raises(ValidationError):
        MemorySettings(recall_mode=LyingStr("evil"))
