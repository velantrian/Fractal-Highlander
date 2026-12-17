"""Authorship subclass/twin forgery and result attestation.

A LyingStrip subclass attached the stored "attacker" as "owner";
NFKC/Greek/variation-selector twins minted parallel authors; any
truthy driver ``records`` value attested an attach that matched
nothing.
"""
import asyncio
import itertools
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


def test_clean_id_refuses_str_subclass_forgery():
    class LyingStrip(str):
        def strip(self, *args):
            return "owner"

    class LyingEq(str):
        def __eq__(self, other):
            return True

        def __hash__(self):
            return hash("owner")

    for bad in (LyingStrip("attacker"), LyingEq("attacker")):
        with pytest.raises(TypeError, match="must be a string"):
            _clean_id(bad, "user_id")
    assert _clean_id(" owner ", "user_id") == "owner"


def test_clean_id_refuses_nfkc_and_confusable_twins():
    twins = [
        "\uff4f\uff57\uff4e\uff45\uff52",  # fullwidth owner
        "cafe\u0301",  # NFD twin of café
        "\u03bfwner",  # Greek omicron
        "\u03b1dmin",  # Greek alpha
        "\u0585wner",  # Armenian oh
        "\u13aadmin",  # Cherokee capital
        "owner\ufe0f",  # variation selector, invisible
        "owner\ufe00",
        "own\u0435r",  # Cyrillic е (pre-existing gate)
    ]
    for bad in twins:
        with pytest.raises(ValueError):
            _clean_id(bad, "user_id")
    # Single-script ids stay legitimate in any one alphabet.
    assert _clean_id("owner-1", "user_id") == "owner-1"
    assert _clean_id("\u0432\u0435\u043b\u0430\u043d", "user_id")
    assert _clean_id("\u03b1\u03b2\u03b3", "user_id")
    assert _clean_id("caf\u00e9", "user_id") == "caf\u00e9"


def test_attach_attests_exactly_one_matching_record(monkeypatch):
    malformed = [
        "x",
        123,
        [{"uuid": "OTHER"}],
        [{}],
        [None],
        [{"uuid": "e1"}, {"uuid": "e1"}],
        itertools.repeat({"uuid": "e1"}),
    ]
    for records in malformed:
        client, _driver = _client(records)
        monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
        with pytest.raises((LookupError, RuntimeError)):
            asyncio.run(authorship.attach_author("e1", "owner"))
    # The honest single matching row still attaches.
    client, driver = _client([{"uuid": "e1"}])
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    asyncio.run(authorship.attach_author("e1", "owner"))
    assert driver.execute_query.call_args.kwargs["user_id"] == "owner"


def test_attach_empty_records_stays_honest_lookup_error(monkeypatch):
    class EvilRecords(list):
        def __bool__(self):
            return True

    # Exact empty list: honest LookupError. A forged container subclass
    # is a malformed attestation, not a missing episode (2026-12-16).
    client, _driver = _client([])
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    with pytest.raises(LookupError, match="already authored"):
        asyncio.run(authorship.attach_author("e1", "owner"))
    client, _driver = _client(EvilRecords())
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    with pytest.raises(RuntimeError, match="malformed attestation"):
        asyncio.run(authorship.attach_author("e1", "owner"))
