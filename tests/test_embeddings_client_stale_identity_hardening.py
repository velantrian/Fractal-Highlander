"""core.embeddings singleton must follow the OPENAI_* identity.

2026-12-16 probe (HOLES 10/10 -> 0/10): the embeddings client was built
once from the lru-cached config and never re-read the env identity, so
rotating OPENAI_API_KEY, removing it, dirtying it, or changing
OPENAI_BASE_URL / OPENAI_ORG_ID / OPENAI_PROJECT_ID all still returned
the stale singleton -- embedding traffic kept flowing under the
previous credential/endpoint/scope, and a revoked key stayed attested
as configured. Mirrors core.llm (test_llm_client_stale_identity_
hardening): env re-read every call, only a length-prefixed SHA-256
identity digest stored, rebuild on change, cache dropped on
revoked/invalid/dirty identity, failed rebuild never re-attests stale.
Local only: AsyncOpenAI is faked, zero external calls.
"""
import pytest

from core import embeddings as emb

_ENV = ("OPENAI_API_KEY", "OPENAI_BASE_URL",
        "OPENAI_ORG_ID", "OPENAI_PROJECT_ID")


@pytest.fixture
def fake_sdk(monkeypatch):
    built = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            built.append(self)

    monkeypatch.setattr(emb, "AsyncOpenAI", FakeClient)
    monkeypatch.setattr(emb, "_aclient", None)
    monkeypatch.setattr(emb, "_aclient_identity", None)
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    return built


def test_same_identity_returns_cached_client(fake_sdk, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    first = emb.get_async_client()
    assert first is not None
    assert first.kwargs == {"api_key": "sk-alpha-111"}
    assert emb.get_async_client() is first
    assert len(fake_sdk) == 1


def test_no_key_returns_none(fake_sdk):
    assert emb.get_async_client() is None
    assert emb._aclient is None
    assert fake_sdk == []


def test_key_rotation_rebuilds_with_new_key(fake_sdk, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    first = emb.get_async_client()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-beta-222")
    second = emb.get_async_client()
    assert second is not first
    assert second.kwargs == {"api_key": "sk-beta-222"}
    assert emb.get_async_client() is second
    assert len(fake_sdk) == 2
    # Rotating back rebuilds again; the dropped client is not resurrected.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    third = emb.get_async_client()
    assert third is not first and third is not second
    assert third.kwargs == {"api_key": "sk-alpha-111"}


def test_key_appearing_after_absent_builds(fake_sdk, monkeypatch):
    assert emb.get_async_client() is None
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    client = emb.get_async_client()
    assert client is not None
    assert client.kwargs == {"api_key": "sk-alpha-111"}


def test_key_removal_drops_cached_client(fake_sdk, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    assert emb.get_async_client() is not None
    monkeypatch.delenv("OPENAI_API_KEY")
    assert emb.get_async_client() is None
    assert emb._aclient is None
    assert emb._aclient_identity is None


@pytest.mark.parametrize("dirty", [
    "sk-alpha-111\u2800",  # invisible twin suffix
    "sk-alpha 111",        # internal whitespace
    " sk-alpha-111",       # leading whitespace, never strip()ed clean
    "sk-alpha-111\u00a0",  # NBSP suffix
    "\u2800\u2800",        # invisible-only
    "...",                 # no visible base
    "k" * 513,             # oversized
    "",
])
def test_invalid_key_after_valid_drops_cached_client(
        fake_sdk, monkeypatch, dirty):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    assert emb.get_async_client() is not None
    monkeypatch.setenv("OPENAI_API_KEY", dirty)
    assert emb.get_async_client() is None
    assert emb._aclient is None
    assert emb._aclient_identity is None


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
    one = emb.get_async_client()
    assert one.kwargs[kwarg] == first
    monkeypatch.setenv(name, second)
    two = emb.get_async_client()
    assert two is not one
    assert two.kwargs[kwarg] == second
    monkeypatch.delenv(name)
    three = emb.get_async_client()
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
    assert emb.get_async_client() is not None
    monkeypatch.setenv(name, value)
    assert emb.get_async_client() is None
    assert emb._aclient is None
    assert emb._aclient_identity is None


def test_identity_digest_stores_no_key(fake_sdk, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    emb.get_async_client()
    assert emb._aclient_identity is not None
    assert "sk-alpha" not in emb._aclient_identity
    # Field-boundary collision must not attest a different identity.
    assert emb._client_identity("ab", "c", "", "") != \
        emb._client_identity("a", "bc", "", "")


def test_failed_rebuild_does_not_return_stale(fake_sdk, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    first = emb.get_async_client()

    def boom(**kwargs):
        raise ValueError("bad endpoint")

    monkeypatch.setattr(emb, "AsyncOpenAI", boom)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-beta-222")
    with pytest.raises(ValueError):
        emb.get_async_client()
    # Still not the stale client on retry: identity never blessed it.
    with pytest.raises(ValueError):
        emb.get_async_client()
    assert emb._aclient is first  # reference kept, never attested


def test_failed_rebuild_then_recovery_builds_new_identity(
        fake_sdk, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-alpha-111")
    first = emb.get_async_client()

    def boom(**kwargs):
        raise ValueError("bad endpoint")

    monkeypatch.setattr(emb, "AsyncOpenAI", boom)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-beta-222")
    with pytest.raises(ValueError):
        emb.get_async_client()

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            fake_sdk.append(self)

    monkeypatch.setattr(emb, "AsyncOpenAI", FakeClient)
    recovered = emb.get_async_client()
    assert recovered is not first
    assert recovered.kwargs == {"api_key": "sk-beta-222"}
    assert emb.get_async_client() is recovered
