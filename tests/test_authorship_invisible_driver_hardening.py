"""Authorship invisible twins, hung/leaking driver, forged records.

Private-use/noncharacter/blank-glyph ids minted invisible authors;
a hung driver hung ingest forever and its raw error could carry the
bolt URI; list/dict subclass records attested an attach over nothing.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import authorship
from core.authorship import _clean_id


def _client(driver):
    return SimpleNamespace(
        ensure_ready=AsyncMock(return_value=SimpleNamespace(driver=driver))
    )


def test_clean_id_refuses_invisible_and_path_twins():
    for bad in (
        "owner\ue000", "owner\ufffe", "owner\u2800", "owner\ufffc",
        "owner\u3164", "\ue000\ufffe", "---", "own/er", "own\\er",
        "owner[admin]", " " * 5000 + "owner",
    ):
        with pytest.raises(ValueError):
            _clean_id(bad, "user_id")
    # Documented strip and single-script ids stay valid.
    assert _clean_id(" owner-1 ", "user_id") == "owner-1"
    assert _clean_id("велан", "user_id") == "велан"


@pytest.mark.asyncio
async def test_hung_driver_times_out_and_error_is_clean(monkeypatch):
    async def hang(*a, **k):
        await asyncio.sleep(10)

    driver = SimpleNamespace(execute_query=hang)
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: _client(driver))
    monkeypatch.setattr(authorship, "_QUERY_TIMEOUT_SECONDS", 0.05)
    with pytest.raises(TimeoutError):
        await authorship.attach_author("ep-1", "owner")

    async def boom(*a, **k):
        raise RuntimeError("bolt://user:SECRET@host db down")

    driver.execute_query = boom
    with pytest.raises(RuntimeError) as excinfo:
        await authorship.attach_author("ep-1", "owner")
    assert "SECRET" not in str(excinfo.value)


@pytest.mark.asyncio
async def test_forged_records_container_cannot_attest(monkeypatch):
    class EvilList(list):
        def __iter__(self):
            return iter([{"uuid": "ep-1"}])

    class EvilDict(dict):
        def __getitem__(self, key):
            return "ep-1"

    driver = SimpleNamespace(
        execute_query=AsyncMock(
            return_value=SimpleNamespace(records=EvilList()))
    )
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: _client(driver))
    # Forged container = malformed attestation, not a missing episode.
    with pytest.raises(RuntimeError, match="malformed attestation"):
        await authorship.attach_author("ep-1", "owner")

    driver.execute_query = AsyncMock(
        return_value=SimpleNamespace(records=[EvilDict()]))
    with pytest.raises(RuntimeError):
        await authorship.attach_author("ep-1", "owner")

    # Honest row still attests.
    driver.execute_query = AsyncMock(
        return_value=SimpleNamespace(records=[{"uuid": "ep-1"}]))
    await authorship.attach_author("ep-1", "owner")
