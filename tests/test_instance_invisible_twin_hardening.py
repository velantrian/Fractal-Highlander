"""Invisible twins must not mint a parallel instance owner.

"velan"+U+E000 (private use, Co), U+FDD0/U+FFFE (noncharacters, Cn),
U+2800 braille blank and U+FFFC object replacement rendered identically
to "velan" yet configured a separate owner partition; an invisible-only
or punctuation-only id attested an owner nobody can read back, and
slash/bracket/backslash forged paths/headers embedding the id.
"""
import pytest

from core.instance import (
    get_instance_user_id,
    require_instance_user_id,
    reset_instance_user_id,
)

INVISIBLE_SUFFIXES = [
    "\ue000", "\uf8ff",          # Co private use
    "\ufdd0", "\ufffe", "\uffff",  # Cn noncharacters
    "\u2800", "\ufffc", "\u115f", "\u1160", "\uffa0",  # invisible blanks
]


@pytest.mark.parametrize("suffix", INVISIBLE_SUFFIXES)
def test_invisible_suffix_twin_refused(monkeypatch, suffix):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan" + suffix)
    with pytest.raises(RuntimeError):
        get_instance_user_id()


@pytest.mark.parametrize("value", ["\ue000", "\u2800", "\ufdd0", "...", "-", "_", "---"])
def test_invisible_or_punctuation_only_owner_refused(monkeypatch, value):
    monkeypatch.setenv("FRACTAL_USER_ID", value)
    with pytest.raises(RuntimeError):
        get_instance_user_id()


@pytest.mark.parametrize("value", ["velan/x", "velan\\x", "velan[x]", "[velan]"])
def test_path_header_forging_owner_refused(monkeypatch, value):
    monkeypatch.setenv("FRACTAL_USER_ID", value)
    with pytest.raises(RuntimeError):
        get_instance_user_id()


def test_legitimate_owners_still_work(monkeypatch):
    for value in ("velan", "owner-1", "owner_2", "user.3", "велан", "velán", "a1"):
        reset_instance_user_id()  # owner is pinned per process; explicit seam
        monkeypatch.setenv("FRACTAL_USER_ID", value)
        assert require_instance_user_id(value) == value


def test_invisible_twin_request_not_owner(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan")
    with pytest.raises(PermissionError):
        require_instance_user_id("velan\ue000")
