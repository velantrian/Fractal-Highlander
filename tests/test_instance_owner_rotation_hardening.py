"""Mid-process FRACTAL_USER_ID rotation must not switch the owner.

get_instance_user_id re-read the environment on every call, so after
"velan" was attested, changing the variable to "attacker" (or the
skeleton twin "ve1an", or deleting it after a non-default owner) made
require_instance_user_id attest the new partition while graph/cache
state still belonged to the old owner. The first attested owner is now
pinned; rotation refuses without echoing either id, rotating back
recovers, and only an explicit reset re-reads the environment.
"""
import pytest

from core.instance import (
    get_instance_user_id,
    require_instance_user_id,
    reset_instance_user_id,
)


def test_rotation_to_another_owner_refused_without_echo(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan")
    assert require_instance_user_id("velan") == "velan"
    monkeypatch.setenv("FRACTAL_USER_ID", "attacker")
    with pytest.raises(RuntimeError) as excinfo:
        require_instance_user_id("attacker")
    assert "attacker" not in str(excinfo.value)
    assert "velan" not in str(excinfo.value)


def test_rotation_to_skeleton_twin_refused(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan")
    assert get_instance_user_id() == "velan"
    monkeypatch.setenv("FRACTAL_USER_ID", "ve1an")
    with pytest.raises(RuntimeError):
        get_instance_user_id()


def test_removal_after_non_default_owner_refused(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "owner-1")
    assert get_instance_user_id() == "owner-1"
    monkeypatch.delenv("FRACTAL_USER_ID")
    with pytest.raises(RuntimeError):
        get_instance_user_id()


def test_default_then_explicit_same_owner_still_works(monkeypatch):
    monkeypatch.delenv("FRACTAL_USER_ID", raising=False)
    assert get_instance_user_id() == "velan"
    monkeypatch.setenv("FRACTAL_USER_ID", "velan")
    assert require_instance_user_id("velan") == "velan"


def test_invalid_after_valid_still_refused(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan")
    assert get_instance_user_id() == "velan"
    monkeypatch.setenv("FRACTAL_USER_ID", "velan\nadmin")
    with pytest.raises(RuntimeError):
        get_instance_user_id()


def test_rotating_back_recovers(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan")
    assert get_instance_user_id() == "velan"
    monkeypatch.setenv("FRACTAL_USER_ID", "attacker")
    with pytest.raises(RuntimeError):
        get_instance_user_id()
    monkeypatch.setenv("FRACTAL_USER_ID", "velan")
    assert require_instance_user_id("velan") == "velan"


def test_explicit_reset_is_the_only_reconfigure_seam(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan")
    assert get_instance_user_id() == "velan"
    monkeypatch.setenv("FRACTAL_USER_ID", "owner-2")
    with pytest.raises(RuntimeError):
        get_instance_user_id()
    reset_instance_user_id()
    assert require_instance_user_id("owner-2") == "owner-2"


def test_failed_first_attestation_does_not_pin(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan\nadmin")
    with pytest.raises(RuntimeError):
        get_instance_user_id()
    monkeypatch.setenv("FRACTAL_USER_ID", "velan")
    assert get_instance_user_id() == "velan"
