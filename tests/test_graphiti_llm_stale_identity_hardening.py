"""Graphiti singleton must not attest a stale LLM identity.

Graphiti/Neo4j are replaceable tools, not the foundation; this adapter
still must not keep sending memory through a rotated-away credential,
endpoint or model. The identity digest covered only NEO4J_* fields and
construction read the lru-cached config, so rotating OPENAI_API_KEY or
changing GRAPHITI_OPENAI_* silently kept the old client (2026-12-16
probe, same class as core.llm/core.embeddings stale-identity fixes).
"""
import pytest

import core.graphiti_client as gc

_ENV = ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "OPENAI_API_KEY",
        "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID",
        "GRAPHITI_OPENAI_MODEL", "GRAPHITI_OPENAI_SMALL_MODEL",
        "GRAPHITI_OPENAI_REASONING_EFFORT")


@pytest.fixture()
def built(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NEO4J_URI", "bolt://a:7687")
    monkeypatch.setenv("NEO4J_USER", "u1")
    monkeypatch.setenv("NEO4J_PASSWORD", "p1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-old")
    calls = []

    class FakeOpenAI:
        def __init__(self, config=None, reasoning=None):
            calls.append((config.api_key, config.base_url, config.model,
                          config.small_model, reasoning))

    class FakeGraphiti:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def close(self):
            pass

    monkeypatch.setattr(gc, "OpenAIClient", FakeOpenAI)
    monkeypatch.setattr(gc, "Graphiti", FakeGraphiti)
    monkeypatch.setattr(gc, "_graphiti_singleton", None)
    return calls


@pytest.mark.parametrize("name,value", [
    ("OPENAI_API_KEY", "sk-new"),
    ("OPENAI_BASE_URL", "https://example.invalid/v1"),
    ("OPENAI_ORG_ID", "org-new"),
    ("OPENAI_PROJECT_ID", "proj-new"),
    ("GRAPHITI_OPENAI_MODEL", "model-new"),
    ("GRAPHITI_OPENAI_SMALL_MODEL", "small-new"),
    ("GRAPHITI_OPENAI_REASONING_EFFORT", "high"),
])
def test_llm_identity_change_refuses_silent_singleton(built, monkeypatch,
                                                     name, value):
    first = gc.get_graphiti_client()
    assert gc.get_graphiti_client() is first
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match="force_new") as excinfo:
        gc.get_graphiti_client()
    # Refusal neither replaces/closes the live client nor echoes secrets.
    assert gc._graphiti_singleton is first
    assert "sk-old" not in str(excinfo.value)
    assert "sk-new" not in str(excinfo.value)
    assert len(built) == 1


def test_force_new_rebuilds_with_fresh_llm_identity(built, monkeypatch):
    first = gc.get_graphiti_client()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-new")
    monkeypatch.setenv("GRAPHITI_OPENAI_MODEL", "model-new")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    second = gc.get_graphiti_client(force_new=True)
    assert second is not first
    assert built[-1][0] == "sk-new"
    assert built[-1][1] == "https://example.invalid/v1"
    assert built[-1][2] == "model-new"
    # New identity is now the attested one: no further refusal.
    assert gc.get_graphiti_client() is second


def test_defaults_and_padding_attest_constructed_values(built, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "  sk-old  ")
    monkeypatch.setenv("GRAPHITI_OPENAI_REASONING_EFFORT", " LOW ")
    first = gc.get_graphiti_client()
    assert built[-1][0] == "sk-old"
    assert built[-1][4] == "low"
    assert built[-1][2] == gc.DEFAULT_GRAPHITI_MODEL
    monkeypatch.setenv("OPENAI_API_KEY", "sk-old")
    monkeypatch.setenv("GRAPHITI_OPENAI_REASONING_EFFORT", "low")
    assert gc.get_graphiti_client() is first


@pytest.mark.parametrize("name,value", [
    ("GRAPHITI_OPENAI_MODEL", "   "),
    ("GRAPHITI_OPENAI_SMALL_MODEL", ""),
    ("GRAPHITI_OPENAI_REASONING_EFFORT", "turbo"),
    ("OPENAI_API_KEY", "sk-old\u2800"),       # braille-blank twin
    ("OPENAI_API_KEY", "sk old"),             # interior whitespace
    ("GRAPHITI_OPENAI_MODEL", "model\u2800"),
    ("OPENAI_BASE_URL", "https://example.invalid/\u200b"),
])
def test_dirty_llm_identity_refused_without_echo(built, monkeypatch,
                                                 name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError) as excinfo:
        gc.get_graphiti_client()
    assert value.strip() not in str(excinfo.value) or not value.strip()
    assert built == []


def test_digest_stores_no_secret(built):
    client = gc.get_graphiti_client()
    assert "sk-old" not in client._identity_digest
    assert "p1" not in client._identity_digest
