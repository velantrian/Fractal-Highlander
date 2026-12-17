"""Invisible/blank twins must not mint parallel persist entries.

persist_outcomes predated the invisible wave: private-use (Co),
noncharacter (Cn), braille-blank and object-replacement suffixes passed
_clean_id, so "chat:abc\\ue000" / owner "owner\\u2800" / episode
"ep\\ue000" each keyed a second entry rendering as the real one.
Kind was also unvalidated (".:.", emoji kind) although ids are minted
as kind:hex, and an invisible-only error attested a phantom reason.
"""
import pytest

from core import persist_outcomes as p


@pytest.fixture(autouse=True)
def _clean():
    p.clear()
    yield
    p.clear()


@pytest.mark.parametrize("pid", [
    "chat:abc\ue000", "chat:abc\ufffe", "chat:abc\u2800",
    "chat:abc\ufffc", "chat:abc\u034f", "\ue000:abc",
    ".:.", "-:abc", "💥:abc", "chat:...", "ｃｈａｔ:abc",
])
def test_invisible_or_unminted_persist_id_refused(pid):
    assert not p.record(pid, {"status": "persisted"}, user_id="owner")
    assert p.get(pid, user_id="owner") is None


@pytest.mark.parametrize("uid", ["owner\ue000", "owner\u2800",
                                 "\u2800", "ｏｗｎｅｒ"])
def test_invisible_owner_twin_refused(uid):
    pid = p.new_persist_id("chat")
    assert not p.record(pid, {"status": "persisted"}, user_id=uid)
    assert p.get(pid, user_id=uid) is None


@pytest.mark.parametrize("ep", ["ep\ue000", "\u2800", "ep\ufffe"])
def test_invisible_episode_twin_refused(ep):
    pid = p.new_persist_id("chat")
    assert not p.record(pid, {"status": "persisted", "episode_uuid": ep},
                        user_id="owner")


def test_invisible_only_error_refused_real_error_kept():
    pid = p.new_persist_id("chat")
    assert not p.record(pid, {"status": "failed", "error": "\ue000\u2800"},
                        user_id="owner")
    assert p.record(pid, {"status": "failed", "error": "disk\ue000 full"},
                    user_id="owner")
    assert p.get(pid, user_id="owner")["error"] == "disk full"


def test_legitimate_ids_still_work():
    pid = p.new_persist_id("document-2")
    p.mark_pending(pid, user_id="владелец")
    assert p.record(pid, {"status": "persisted",
                          "episode_uuid": "ep-1_2.3"}, user_id="владелец")
    assert p.get(pid, user_id="владелец")["status"] == "persisted"
