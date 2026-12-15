"""Authorship gates: erased/quarantined/foreign-authored episodes refuse."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import authorship
from core.authorship import _clean_id


def _client(records):
    driver = SimpleNamespace(
        execute_query=AsyncMock(return_value=SimpleNamespace(records=records))
    )
    client = SimpleNamespace(
        ensure_ready=AsyncMock(return_value=SimpleNamespace(driver=driver))
    )
    return client, driver


def test_attach_query_gates_visibility_author_and_duplicate_user(monkeypatch):
    client, driver = _client([{"uuid": "e1"}])
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    asyncio.run(authorship.attach_author("e1", "owner"))
    query = driver.execute_query.call_args.args[0]
    # Erased/quarantined memory must not collect a fresh author edge.
    assert "coalesce(e.deleted, false) = false" in query
    assert "coalesce(e.erasure_quarantined, false) = false" in query
    # A different existing author blocks a second AUTHORED edge; the same
    # author re-attaching stays idempotent via all(... = $user_id).
    assert "OPTIONAL MATCH (other:User)-[:AUTHORED]->(e)" in query
    assert "all(o IN authors WHERE o.user_id = $user_id)" in query
    # Duplicate User nodes for one identity must not let MERGE pick one.
    assert "size(users) <= 1" in query
    # All gates run before any MERGE writes.
    assert query.index("size(users) <= 1") < query.index("MERGE (u:User")


def test_attach_refusal_is_honest_lookup_error(monkeypatch):
    client, _driver = _client([])
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    with pytest.raises(LookupError, match="already authored by another user"):
        asyncio.run(authorship.attach_author("e1", "owner"))


def test_clean_id_rejects_internal_whitespace_and_homoglyph_mix():
    with pytest.raises(ValueError, match="whitespace"):
        _clean_id("own er", "user_id")
    with pytest.raises(ValueError, match="mix Cyrillic and Latin"):
        _clean_id("own\u0435r", "user_id")  # Cyrillic е inside Latin
    # Single-script ids in either alphabet and documented strip stay valid.
    assert _clean_id("owner", "user_id") == "owner"
    assert _clean_id("\u0432\u0435\u043b\u0430\u043d", "user_id") == "\u0432\u0435\u043b\u0430\u043d"
    assert _clean_id(" e1 ", "episode_uuid") == "e1"
