"""Erasure guard boundary: dirty input must fail closed before the driver."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.erasure_guard import (
    admit_search_candidates, candidate_key, erase_node, last_erasure_at,
    live_previous_episode_uuids, quarantine_unconfirmed_episode,
    require_erasure_revision, require_erasure_state, require_group_writable,
)


def _graphiti(records):
    driver = SimpleNamespace(execute_query=AsyncMock(
        return_value=SimpleNamespace(records=records)))
    return SimpleNamespace(driver=driver), driver


@pytest.mark.asyncio
@pytest.mark.parametrize("hard", ["yes", "false", 1, 0, [], object()])
async def test_erase_hard_must_be_bool_before_any_driver_call(hard):
    graphiti, driver = _graphiti([])
    with pytest.raises(ValueError, match="hard must be a bool"):
        await erase_node(graphiti, uuid="u1", hard=hard)
    driver.execute_query.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("uuid", [None, "", "u\u200b1", "u\n1", "x" * 513, 123])
async def test_erase_uuid_must_be_clean_identity(uuid):
    graphiti, driver = _graphiti([])
    with pytest.raises(ValueError):
        await erase_node(graphiti, uuid=uuid, hard=False)
    driver.execute_query.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("uuid", [None, "", "u\n1", 123])
async def test_quarantine_uuid_must_be_clean_identity(uuid):
    graphiti, driver = _graphiti([])
    with pytest.raises(ValueError):
        await quarantine_unconfirmed_episode(graphiti, uuid)
    driver.execute_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_admit_dirty_candidates_excluded_not_crashing():
    graphiti, driver = _graphiti([])
    result = await admit_search_candidates(graphiti, [
        "abc",
        {"type": "episode", "uuid": "u"},
        {"type": ["x"], "uuid": "u", "group_id": "g"},
        {"type": "episode", "uuid": " u ", "group_id": "g"},
        {"type": "episode", "uuid": "u", "group_id": "g", "_raw_text": "ab"},
        {"type": "episode", "uuid": "v", "group_id": "g", "_raw_text": ["only"]},
        {"type": "unknown", "uuid": "w", "group_id": "g"},
    ])
    assert result == set()
    driver.execute_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_admit_conflicting_duplicate_keys_not_last_wins():
    graphiti, driver = _graphiti([])
    result = await admit_search_candidates(graphiti, [
        {"type": "episode", "uuid": "u", "group_id": "g", "_raw_text": ["a", "b"]},
        {"type": "episode", "uuid": "u", "group_id": "g"},
    ])
    assert result == set()
    driver.execute_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_admit_rejects_non_list_and_oversized():
    graphiti, _ = _graphiti([])
    with pytest.raises(ValueError):
        await admit_search_candidates(graphiti, "abc")
    with pytest.raises(ValueError):
        await admit_search_candidates(graphiti, [{}] * 10001)


def test_candidate_key_dirty_is_sentinel():
    assert candidate_key({"type": "episode", "uuid": "u", "group_id": "g"}) == ("episode", "u", "g")
    assert candidate_key({"type": "episode", "uuid": ["u"], "group_id": "g"}) == ("", "", "")
    assert candidate_key(None) == ("", "", "")


@pytest.mark.asyncio
@pytest.mark.parametrize("expected", [True, "1", None, (1,), (True, False), (1, "no"), (-1, False)])
async def test_require_erasure_state_validates_expected(expected):
    graphiti, driver = _graphiti([{"revision": 1, "open": False}])
    with pytest.raises(ValueError):
        await require_erasure_state(graphiti, expected)
    driver.execute_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_require_revision_group_and_observation_validated():
    graphiti, driver = _graphiti([])
    with pytest.raises(ValueError):
        await require_erasure_revision(graphiti, 0, group_id="g\nforged")
    driver.execute_query.assert_not_awaited()
    graphiti, _ = _graphiti([{"n": "0"}])
    with pytest.raises(RuntimeError, match="invalid"):
        await require_erasure_revision(graphiti, 0, group_id="g")


@pytest.mark.asyncio
async def test_group_writable_string_false_is_invalid_observation():
    graphiti, _ = _graphiti([{"n": 0, "recall_unsettled": "false",
                              "ingest_unsettled": False, "chat_unsettled": False}])
    with pytest.raises(RuntimeError, match="invalid"):
        await require_group_writable(graphiti, "g")


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [True, 0, -1, "10", 1001])
async def test_live_previous_limit_validated(limit):
    graphiti, driver = _graphiti([])
    with pytest.raises(ValueError):
        await live_previous_episode_uuids(graphiti, "g", None, limit=limit)
    driver.execute_query.assert_not_awaited()


@pytest.mark.asyncio
async def test_live_previous_empty_observation_is_error_not_index():
    graphiti, _ = _graphiti([])
    with pytest.raises(RuntimeError, match="unavailable"):
        await live_previous_episode_uuids(graphiti, "g", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("records", [[{"at": 123}], [{"at": "garbage"}], ["x"], [{}, {}]])
async def test_last_erasure_at_dirty_observation(records):
    graphiti, _ = _graphiti(records)
    with pytest.raises(RuntimeError, match="invalid|unavailable"):
        await last_erasure_at(graphiti)
