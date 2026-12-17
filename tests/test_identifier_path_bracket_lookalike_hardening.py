"""Slash/backslash/square-bracket look-alikes in identifiers."""
import pytest
from core.identity import _clean_label
from core.instance import get_instance_user_id
from core.observer import _plain_id
from core.text_utils import IDENTIFIER_PATH_BRACKET_LOOKALIKES

LOOKALIKES = [
    0x2044, 0x2215, 0x2571, 0x2572, 0x29F5, 0x29F6, 0x29F7, 0x29F8,
    0x29F9, 0x2E4A,
    0x2045, 0x2046, 0x23A1, 0x23A4, 0x2772, 0x2773, 0x27E6, 0x27E7,
    0x27EC, 0x27ED, 0x298B, 0x298C, 0x2997, 0x2998, 0x29D8, 0x29D9,
    0x2E22, 0x2E23, 0x2E55, 0x2E56, 0x3010, 0x3011, 0x3014, 0x3015,
    0x3016, 0x3017, 0x301A, 0x301B,
]


@pytest.mark.parametrize("cp", LOOKALIKES)
def test_lookalike_refused_on_all_identity_surfaces(cp, monkeypatch):
    ident = "velan" + chr(cp) + "x"
    monkeypatch.setenv("FRACTAL_USER_ID", ident)
    with pytest.raises(RuntimeError):
        get_instance_user_id()
    with pytest.raises(ValueError):
        _clean_label(ident, "user_id")
    with pytest.raises(ValueError):
        _plain_id(ident)


def test_registry_covers_probed_set():
    assert {chr(cp) for cp in LOOKALIKES} <= IDENTIFIER_PATH_BRACKET_LOOKALIKES


@pytest.mark.parametrize("ident", [
    "velan", "\u0412\u0435\u043b\u0430\u043d", "velan-1", "velan_1",
    "velan.1", "velan@home", "velan+tag", "caf\u00e9",
])
def test_honest_ids_stay_legal(ident, monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", ident)
    assert get_instance_user_id() == ident
    assert _clean_label(ident, "user_id") == ident
    assert _plain_id(ident) == ident


def test_person_name_not_restricted():
    name = "\u0412\u0435\u043b\u0430\u043d " + chr(0x3010) + "x" + chr(0x3011)
    assert _clean_label(name, "person_name") == name
