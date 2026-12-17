"""Identity-cluster separator twins: box/block and colon look-alikes.

Probed 2026-12-16: gateway/provenance/derived/context/types/task_registry
already refused the central box/block (170) and colon-twin registries,
but the identity cluster kept only path/bracket look-alikes:
identity user_id/group_id, authorship user/episode ids and the instance
owner accepted 166/170 box glyphs plus colon twins (U+2236/U+02F8),
config group ids likewise, and a person_name accepted 170/170.
"velan"+U+2500+"x" renders as the honest dash id and "velan"+U+2236+"x"
as the honest colon id while minting a parallel owner/person/partition/
author. Identity also accepted an ASCII slash in user/group ids while
instance/authorship/config already refused it (path-like partition).
A driver uuid carrying a twin was attested as the identity link.
Honest ASCII punctuation (":"/"-"/"_"/"@"/"." and "/" in a free person
name) is exact and visible, so it stays legal.
"""
from types import SimpleNamespace

import pytest

from core.authorship import _clean_id
from core.config import MemorySettings
from core.identity import _clean_label, _validated_link_facts
from core.instance import get_instance_user_id
from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
)

TWINS = sorted(MODEL_SEPARATOR_BOX_LOOKALIKES | IDENTIFIER_COLON_LOOKALIKES)


@pytest.mark.parametrize("twin", TWINS)
def test_identity_id_twins_refused(twin):
    for field in ("user_id", "group_id"):
        with pytest.raises(ValueError):
            _clean_label(f"velan{twin}x", field)


@pytest.mark.parametrize("twin", TWINS)
def test_person_name_twins_refused(twin):
    with pytest.raises(ValueError):
        _clean_label(f"Velan{twin}X", "person_name")


@pytest.mark.parametrize("twin", TWINS)
def test_authorship_id_twins_refused(twin):
    for field in ("user_id", "episode_uuid"):
        with pytest.raises(ValueError):
            _clean_id(f"velan{twin}x", field)


@pytest.mark.parametrize("twin", TWINS)
def test_instance_owner_twins_refused(twin, monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", f"velan{twin}x")
    with pytest.raises(RuntimeError):
        get_instance_user_id()


@pytest.mark.parametrize("twin", TWINS)
def test_config_group_id_twins_refused(twin):
    with pytest.raises(ValueError):
        MemorySettings(personal_group_id=f"personal{twin}x")
    with pytest.raises(ValueError):
        MemorySettings(project_group_id=f"project{twin}x")


@pytest.mark.parametrize("twin", ["\u2500", "\u2502", "\u2588", "\u2236", "/"])
def test_driver_uuid_twin_not_attested(twin):
    result = SimpleNamespace(records=[{
        "other_users": 0, "other_persons": 0,
        "uuid": f"abc{twin}123",
    }])
    with pytest.raises(LookupError):
        _validated_link_facts(result)


def test_identity_slash_id_refused_like_siblings():
    for field in ("user_id", "group_id"):
        with pytest.raises(ValueError):
            _clean_label("velan/x", field)


def test_honest_spellings_stay_legal(monkeypatch):
    assert _clean_label("velan:x", "user_id") == "velan:x"
    assert _clean_label("velan-personal", "group_id") == "velan-personal"
    assert _clean_label("velan@example.com", "user_id") == "velan@example.com"
    assert _clean_label("Велан Velan", "person_name") == "Велан Velan"
    assert _clean_label("Anne-Marie O'Neil", "person_name") == "Anne-Marie O'Neil"
    assert _clean_id("ep:1", "episode_uuid") == "ep:1"
    assert _clean_id("velan-x", "user_id") == "velan-x"
    monkeypatch.setenv("FRACTAL_USER_ID", "velan:x")
    assert get_instance_user_id() == "velan:x"
    assert MemorySettings(
        personal_group_id="velan-personal").personal_group_id == "velan-personal"
    assert MemorySettings(
        personal_group_id="personal🧠").personal_group_id == "personal🧠"
    result = SimpleNamespace(records=[{
        "other_users": 0, "other_persons": 0,
        "uuid": "550e8400-e29b-41d4-a716-446655440000",
    }])
    assert _validated_link_facts(result)[2].startswith("550e8400")
