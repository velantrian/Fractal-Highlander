"""Instance owner twin/subclass forgery hardening (2026-12-15).

Probed: NFD "vela\\u0301n" was stored raw beside NFC "vel\\u00e1n" as a
parallel owner partition (NFKC composition hid it from the mixed-script
check); a str subclass with a lying encode() attested a stored
"attacker" as the configured owner; a multi-megabyte env value was
strip()-scanned whole before the length cap.
"""
import pytest

from core.instance import (
    get_instance_user_id,
    require_instance_user_id,
    reset_instance_user_id,
)


@pytest.mark.parametrize("twin", [
    "vela\u0301n",          # NFD twin of NFC velán
    "\u0439".replace("\u0439", "\u0438\u0306"),  # decomposed й
    "velan\ufe0f",          # variation selector
    "velan\u20dd",          # enclosing mark
    "\uff56\uff45\uff4c\uff41\uff4e",  # fullwidth velan
    "\ufb01le",             # ligature
])
def test_owner_twin_spellings_refused(monkeypatch, twin):
    monkeypatch.setenv("FRACTAL_USER_ID", twin)
    with pytest.raises(RuntimeError):
        get_instance_user_id()


def test_owner_nfc_and_pure_cyrillic_kept(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "vel\u00e1n")
    assert get_instance_user_id() == "vel\u00e1n"
    reset_instance_user_id()  # owner is pinned per process; explicit seam
    monkeypatch.setenv("FRACTAL_USER_ID", "велан")
    assert get_instance_user_id() == "велан"


def test_owner_huge_env_refused_before_strip(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", " " * 100_000 + "velan")
    with pytest.raises(RuntimeError):
        get_instance_user_id()


def test_require_rejects_str_subclass_lying_encode(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan")

    class Evil(str):
        def encode(self, *args, **kwargs):
            return b"velan"

    with pytest.raises(PermissionError):
        require_instance_user_id(Evil("attacker"))
    # Even a subclass storing the right text is not the plain id.
    with pytest.raises(PermissionError):
        require_instance_user_id(Evil("velan"))
    assert require_instance_user_id("velan") == "velan"


def test_require_rejects_nfd_twin_of_owner(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "vel\u00e1n")
    with pytest.raises(PermissionError):
        require_instance_user_id("vela\u0301n")
