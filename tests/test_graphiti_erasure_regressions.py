from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from core import erasure_dry_run, erasure_scope, graphiti_client, identity


@pytest.mark.asyncio
async def test_graphiti_single_and_batch_follow_provider_contract(monkeypatch):
    fetch = AsyncMock(return_value=[[1.0, 0.0], [0.0, 1.0]])
    single = AsyncMock(return_value=[1.0, 0.0])
    monkeypatch.setattr(graphiti_client, "get_embedding_batch", fetch)
    monkeypatch.setattr(graphiti_client, "get_embedding", single)
    embedder = graphiti_client.CustomEmbedder()

    # create(list) returns the first vector only, so it embeds only the
    # first text; create_batch embeds and returns every text.
    assert await embedder.create(["first", "second"]) == [1.0, 0.0]
    single.assert_awaited_once_with("first")
    assert await embedder.create_batch(["first", "second"]) == [
        [1.0, 0.0], [0.0, 1.0]
    ]
    assert fetch.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vectors",
    [[[1.0]], [[1.0], [2.0, 3.0]], [[], []], [[1.0], None]],
)
async def test_graphiti_rejects_an_invalid_provider_batch(monkeypatch, vectors):
    monkeypatch.setattr(graphiti_client, "get_embedding_batch", AsyncMock(return_value=vectors))
    with pytest.raises(RuntimeError):
        await graphiti_client.CustomEmbedder().create_batch(["first", "second"])


@pytest.mark.asyncio
async def test_graphiti_empty_batch_does_not_call_provider(monkeypatch):
    fetch = AsyncMock(return_value=[])
    monkeypatch.setattr(graphiti_client, "get_embedding_batch", fetch)
    embedder = graphiti_client.CustomEmbedder()

    assert await embedder.create_batch([]) == []
    with pytest.raises(ValueError, match="empty"):
        await embedder.create([])
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_graphiti_rejects_bare_string_as_a_batch(monkeypatch):
    fetch = AsyncMock(return_value=[])
    monkeypatch.setattr(graphiti_client, "get_embedding_batch", fetch)
    with pytest.raises(TypeError, match="sequence of strings"):
        await graphiti_client.CustomEmbedder().create_batch("text")
    fetch.assert_not_awaited()


@pytest.mark.asyncio
async def test_identity_uses_personal_entity_and_preserves_a_uuid(monkeypatch):
    query = AsyncMock(return_value=SimpleNamespace(records=[{"other_users": 0, "other_persons": 0, "uuid": "existing"}]))
    graph = SimpleNamespace(driver=SimpleNamespace(execute_query=query))
    monkeypatch.setattr(identity, "get_graphiti_client", lambda: SimpleNamespace(
        ensure_ready=AsyncMock(return_value=graph)
    ))

    await identity.ensure_user_identity_entity("account-a", "Mira")

    cypher = query.await_args.args[0]
    assert "MERGE (p:Entity {name: $person_name, group_id: 'personal'})" in cypher
    assert "coalesce(p.uuid, randomUUID())" in cypher
    assert query.await_args.kwargs == {"user_id": "account-a", "person_name": "Mira"}


@pytest.mark.asyncio
async def test_identity_failure_reaches_the_caller(monkeypatch):
    client = Mock(side_effect=RuntimeError("database unavailable"))
    monkeypatch.setattr(identity, "get_graphiti_client", client)
    with pytest.raises(RuntimeError, match="database unavailable"):
        await identity.ensure_user_identity_entity("account-a", "Mira")


@pytest.mark.asyncio
async def test_identity_empty_result_is_not_success(monkeypatch):
    query = AsyncMock(return_value=SimpleNamespace(records=[]))
    graph = SimpleNamespace(driver=SimpleNamespace(execute_query=query))
    monkeypatch.setattr(identity, "get_graphiti_client", lambda: SimpleNamespace(
        ensure_ready=AsyncMock(return_value=graph)
    ))
    with pytest.raises(LookupError):
        await identity.ensure_user_identity_entity("account-a", "Mira")


@pytest.mark.asyncio
async def test_dry_run_reports_changed_or_missing_episode_without_losing_other_results(monkeypatch):
    async def rows(_graph, cypher, **_params):
        if "head(labels(n))" in cypher:
            return [{"label": "Episodic", "grp": "personal", "n": 2}]
        if "WHERE e.deleted = true" in cypher:
            return [
                {"uuid": "gone", "grp": "unresolved"},
                {"uuid": "moved", "grp": "personal"},
                {"uuid": "present", "grp": "personal"},
            ]
        if "RETURN DISTINCT e.group_id AS g" in cypher:
            return [{"g": "personal"}, {"g": "unresolved"}, {"g": "untouched"}]
        if " AS c" in cypher:
            return [{"c": 0}]
        return []

    monkeypatch.setattr(erasure_dry_run, "_rows", rows)
    seed = AsyncMock(side_effect=[
        None, erasure_scope.Seed("moved", "other", ""), erasure_scope.Seed("present", "personal", "")
    ])
    monkeypatch.setattr(erasure_dry_run, "seed_from_node", seed)
    compute = AsyncMock(return_value=erasure_scope.Area())
    monkeypatch.setattr(erasure_dry_run, "compute_area", compute)

    result = await erasure_dry_run.dry_run(None)

    assert result["read_only"]
    assert not result["scope_complete"]
    assert result["flagged_episodes"] == 3
    assert [row["episode"] for row in result["per_episode"]] == ["present"]
    assert result["flagged_episodes_skipped"] == [
        {"uuid": "gone", "group": "unresolved", "reason": "SEED_UNAVAILABLE"},
        {"uuid": "moved", "group": "personal", "reason": "SCOPE_CHANGED"},
    ]
    assert result["groups_touched_after_migration"] == ["personal"]
    assert result["groups_scope_unknown"] == ["other", "personal", "unresolved"]
    assert result["groups_untouched_after_migration"] == ["untouched"]
    compute.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("group", "any_group", "claim"),
    [(None, False, None), (" ", False, None), (None, True, "claim-a")],
)
async def test_late_write_rejects_unscoped_containment(monkeypatch, group, any_group, claim):
    rows = AsyncMock(return_value=[])
    monkeypatch.setattr(erasure_scope, "_rows", rows)
    with pytest.raises(ValueError, match="group_id"):
        await erasure_scope.mark_late_write(
            None, group, 1, ["episode-a"], any_group=any_group, ingest_claim_key=claim
        )
    rows.assert_not_awaited()


@pytest.mark.asyncio
async def test_late_write_keeps_explicit_global_chat_mode(monkeypatch):
    rows = AsyncMock(return_value=[{"marked": 1, "events": ["event-a"]}])
    monkeypatch.setattr(erasure_scope, "_rows", rows)
    assert await erasure_scope.mark_late_write(
        None, None, 1, ["episode-a"], any_group=True
    ) == {"marked": 1, "events": ["event-a"]}
    assert rows.await_args.kwargs["any"] is True
