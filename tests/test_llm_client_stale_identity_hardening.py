"""core.llm singleton must follow the OPENAI_* identity, not resurrect it.

2026-12-16 probe (HOLES 6/6 -> 0/6): after a client was built, rotating
OPENAI_API_KEY, removing it, dirtying it with an invisible twin, or
changing OPENAI_BASE_URL / OPENAI_ORG_ID / OPENAI_PROJECT_ID all still
returned the stale singleton -- memory kept flowing under the previous
credential/endpoint/scope, and a revoked key stayed attested as
configured. graphiti_client already guards its identity this way; llm
now stores only a length-prefixed SHA-256 digest of the identity.
Local only: AsyncOpenAI is faked, zero external calls.
"""
import pytest

from core import llm

_ENV = ("OPENAI_API_KEY", "OPENAI_BASE_URL",
        "OPENAI_ORG_ID", "OPENAI_PROJECT_ID")


@pytest.fixture
def fake_sdk(monkeypatch):
    built = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            built.append(self)

    monkeypatch.setattr(llm, "AsyncOpenAI", FakeClient)
    monkeypatch.setattr(llm, "_aclient", None)
    monkeypatch.setattr(llm, "_aclient_identity", None)
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    return built


def test_same_identity_returns_cached_client(fake_sdk, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    first = llm.get_async_client()
    assert first is not None
    assert first.kwargs == {"api_key": "sk-alpha-111"}
    assert llm.get_async_client() is first
    assert len(fake_sdk) == 1


def test_key_rotation_rebuilds_with_new_key(fake_sdk, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    first = llm.get_async_client()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-beta-222")
    second = llm.get_async_client()
    assert second is not first
    assert second.kwargs == {"api_key": "sk-beta-222"}
    assert llm.get_async_client() is second
    assert len(fake_sdk) == 2


def test_key_removal_drops_cached_client(fake_sdk, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    assert llm.get_async_client() is not None
    monkeypatch.delenv("OPENAI_API_KEY")
    assert llm.get_async_client() is None
    assert llm._aclient is None
    assert llm._aclient_identity is None


@pytest.mark.parametrize("dirty", ["sk-alpha-111\u2800", "sk-alpha 111", ""])
def test_invalid_key_after_valid_drops_cached_client(
        fake_sdk, monkeypatch, dirty):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    assert llm.get_async_client() is not None
    monkeypatch.setenv("OPENAI_API_KEY", dirty)
    assert llm.get_async_client() is None
    assert llm._aclient is None


@pytest.mark.parametrize("name,first,second,kwarg", [
    ("OPENAI_BASE_URL", "https://one.example/v1",
     "https://two.example/v1", "base_url"),
    ("OPENAI_ORG_ID", "org-one", "org-two", "organization"),
    ("OPENAI_PROJECT_ID", "proj-one", "proj-two", "project"),
])
def test_scope_change_rebuilds(fake_sdk, monkeypatch, name, first, second,
                               kwarg):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    monkeypatch.setenv(name, first)
    one = llm.get_async_client()
    assert one.kwargs[kwarg] == first
    monkeypatch.setenv(name, second)
    two = llm.get_async_client()
    assert two is not one
    assert two.kwargs[kwarg] == second
    monkeypatch.delenv(name)
    three = llm.get_async_client()
    assert three is not two
    assert kwarg not in three.kwargs


@pytest.mark.parametrize("name,value", [
    ("OPENAI_BASE_URL", "https://exa mple.example/v1"),
    ("OPENAI_ORG_ID", "org\u200bone"),
    ("OPENAI_PROJECT_ID", "p" * 2049),
])
def test_dirty_scope_field_refused_and_drops_cache(
        fake_sdk, monkeypatch, name, value):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    assert llm.get_async_client() is not None
    monkeypatch.setenv(name, value)
    assert llm.get_async_client() is None
    assert llm._aclient is None


def test_identity_digest_stores_no_key(fake_sdk, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    llm.get_async_client()
    assert llm._aclient_identity is not None
    assert "sk-alpha" not in llm._aclient_identity
    # Field-boundary collision must not attest a different identity.
    assert llm._client_identity("ab", "c", "", "") != \
        llm._client_identity("a", "bc", "", "")


def test_failed_rebuild_does_not_return_stale(fake_sdk, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    first = llm.get_async_client()

    def boom(**kwargs):
        raise ValueError("bad endpoint")

    monkeypatch.setattr(llm, "AsyncOpenAI", boom)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-beta-222")
    with pytest.raises(ValueError):
        llm.get_async_client()
    # Still not the stale client on retry: identity never blessed it.
    with pytest.raises(ValueError):
        llm.get_async_client()
    assert llm._aclient is first  # reference kept, never attested
