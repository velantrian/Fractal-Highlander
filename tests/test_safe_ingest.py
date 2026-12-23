from unittest.mock import AsyncMock, Mock, patch

import pytest
from tests.helpers.fence import mock_ingest_revision  # noqa: F401
from pydantic import BaseModel, ValidationError

from core.safe_graphiti import filter_graphiti_results
from knowledge.ingest import ingest_text_document


def test_filter_graphiti_results_with_malformed_data():
    class MockEntity:
        def __init__(self, uuid, name, summary=""):
            self.uuid = uuid
            self.name = name
            self.summary = summary
            self.node_type = "Entity"

    class MockEdge:
        def __init__(self, source, target, rel_type):
            self.source_node_uuid = source
            self.target_node_uuid = target
            self.relationship_type = rel_type

    mock_results = Mock()
    mock_results.extracted_entities = [
        MockEntity("uuid1", "Valid Entity"),
        MockEntity(None, "Invalid - No UUID"),
        MockEntity("uuid2", None),
        None,
    ]
    mock_results.extracted_edges = [
        MockEdge("uuid1", "uuid2", "RELATES_TO"),
        MockEdge(None, "uuid2", "NO_SOURCE"),
        None,
    ]

    filtered = filter_graphiti_results(mock_results)

    assert len(filtered["entities"]) == 1
    assert filtered["entities"][0]["uuid"] == "uuid1"
    assert filtered["dropped_entities"] == 3
    assert len(filtered["edges"]) == 1
    assert filtered["edges"][0]["relationship_type"] == "RELATES_TO"
    assert filtered["dropped_edges"] == 2


def _real_graphiti_result():
    """What graphiti_core's add_episode really returns: ``nodes``/``edges``."""
    from datetime import datetime, timezone

    from graphiti_core.edges import EntityEdge
    from graphiti_core.graphiti import AddEpisodeResults
    from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode

    now = datetime.now(timezone.utc)
    mira, cabinet = (
        EntityNode(name=name, group_id="g", labels=["Entity"], created_at=now)
        for name in ("Mira", "Шкаф")
    )
    edge = EntityEdge(
        group_id="g", source_node_uuid=mira.uuid, target_node_uuid=cabinet.uuid,
        created_at=now, name="KEEPS_IN", fact="Mira keeps it in the cabinet.",
    )
    episode = EpisodicNode(
        name="e", group_id="g", source=EpisodeType.text, source_description="t",
        content="c", valid_at=now, created_at=now,
    )
    return AddEpisodeResults(
        episode=episode, episodic_edges=[], nodes=[mira, cabinet], edges=[edge],
        communities=[], community_edges=[],
    )


def test_real_graphiti_result_is_read_without_loss():
    result = _real_graphiti_result()
    out = filter_graphiti_results(result)
    assert out["status"] == "OK"
    assert [e["name"] for e in out["entities"]] == ["Mira", "Шкаф"]
    assert out["edges"][0]["relationship_type"] == "KEEPS_IN"
    assert out["dropped_entities"] == out["dropped_edges"] == 0
    assert out["errored_entities"] == out["errored_edges"] == 0


def test_real_graphiti_result_still_reports_a_broken_element():
    result = _real_graphiti_result()
    result.nodes[0].name = ""
    result.edges[0].name = ""
    out = filter_graphiti_results(result)
    assert out["status"] == "PARTIAL"
    assert (out["dropped_entities"], out["dropped_edges"]) == (1, 1)


def test_result_with_neither_spelling_is_not_an_empty_extraction():
    out = filter_graphiti_results(object())
    assert out["status"] == "DEGRADED_ERROR"
    assert (out["errored_entities"], out["errored_edges"]) == (1, 1)


@pytest.mark.asyncio
async def test_ingest_validation_failure_is_fail_closed():
    """Malformed provider output must not be recovered into a successful ingest."""

    class DummyModel(BaseModel):
        x: int

    with pytest.raises(ValidationError) as exc_info:
        DummyModel(x="not an int")

    graphiti = Mock()
    graphiti.add_episode = AsyncMock(side_effect=exc_info.value)
    graphiti.driver = Mock()

    with (
        patch("knowledge.ingest.episode_exists", new=AsyncMock(return_value=False)),
        patch(
            "knowledge.ingest.acquire_ingest_claim",
            new=AsyncMock(return_value="test-claim-token"),
        ),
        patch("knowledge.ingest.mark_ingest_claim_failed", new=AsyncMock()) as hold_claim,
        patch("knowledge.ingest.mark_ingest_claim_write_attempt", new=AsyncMock(return_value=1)),
        patch(
            "knowledge.ingest.mark_ingest_claim_episode_created",
            new=AsyncMock(),
        ) as mark_created,
        patch(
            "knowledge.ingest.finalize_episode_identity",
            new=AsyncMock(),
        ) as finalize,
    ):
        result = await ingest_text_document(
            graphiti,
            "Test content",
            source_description="Test Source",
            user_id="test-user",
        )

    assert result["completeness"] == "unconfirmed"
    assert result["unconfirmed_writes"] == 1
    assert result["added"] == 0
    assert result["skipped"] == 0
    assert any("ValidationError" in warning for warning in result["warnings"])
    hold_claim.assert_awaited_once()
    mark_created.assert_not_awaited()
    finalize.assert_not_awaited()
