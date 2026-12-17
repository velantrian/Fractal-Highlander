"""Authorship Mc-virama invisible twins.

Mc-class viramas render as nothing after a base letter, so
"owner" + U+A9C0 (and its six siblings) minted a visually identical
but distinct author/episode identity past the blank-glyph, category,
NFKC and mixed-script checks -- the same twin core.read_receipts and
knowledge.retrieval already refuse. Visible Mc vowel signs in a
single-script Indic id are real letters and stay legitimate.
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import authorship
from core.authorship import _MC_VIRAMAS, _clean_id


def test_clean_id_refuses_mc_virama_twins():
    # Eight Mc viramas (incl. U+1B44 Balinese, added 2026-12-16)
    # + two musical combining stems (U+1D165/U+1D16D),
    # the same ten every other layer refuses.
    assert len(_MC_VIRAMAS) == 16  # +6 from full Mc ccc=9 scan 2026-12-16
    for virama in _MC_VIRAMAS:
        for bad in (f"owner{virama}", f"ep-1{virama}", f"{virama}owner"):
            with pytest.raises(ValueError):
                _clean_id(bad, "user_id")
            with pytest.raises(ValueError):
                _clean_id(bad, "episode_uuid")


def test_visible_mc_and_single_script_ids_stay_valid():
    # Devanagari vowel sign U+093E is a visible Mc letter, not a virama.
    assert _clean_id("काम", "user_id") == "काम"
    assert _clean_id(" owner-1 ", "user_id") == "owner-1"
    assert _clean_id("велан", "user_id") == "велан"
    assert _clean_id("ep-1", "episode_uuid") == "ep-1"


@pytest.mark.asyncio
async def test_attach_author_never_reaches_driver_with_virama_twin(monkeypatch):
    driver = SimpleNamespace(
        execute_query=AsyncMock(
            return_value=SimpleNamespace(records=[{"uuid": "ep-1"}]))
    )
    client = SimpleNamespace(
        ensure_ready=AsyncMock(return_value=SimpleNamespace(driver=driver))
    )
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    with pytest.raises(ValueError):
        await authorship.attach_author("ep-1", "owner\ua9c0")
    with pytest.raises(ValueError):
        await authorship.attach_author("ep-1\ua9c0", "owner")
    driver.execute_query.assert_not_called()
    # Honest attach still attests exactly once.
    await authorship.attach_author("ep-1", "owner")
    driver.execute_query.assert_called_once()
