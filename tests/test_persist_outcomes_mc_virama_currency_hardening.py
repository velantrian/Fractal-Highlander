"""Currency phantoms + Mc-virama/Me/VS error twins in persist_outcomes.

_has_visible_base counted every S category, so a bare "$"/"€" (Sc)
attested a persist suffix, owner and episode_uuid; _clean_error kept
the nine Mc viramas, Me enclosing marks and stray variation selectors,
so "disk full"+U+A9C0 echoed as a twin of the honest error and a
virama-only / punctuation-only error attested a phantom reason.
"""
import pytest

from core import persist_outcomes as p

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]


@pytest.fixture(autouse=True)
def _clean():
    p.clear()
    yield
    p.clear()


@pytest.mark.parametrize("phantom", ["$", "€", "£", "¥"])
def test_currency_only_suffix_owner_episode_refused(phantom):
    assert not p.record(f"chat:{phantom}", {"status": "persisted"},
                        user_id="owner")
    pid = p.new_persist_id("chat")
    assert not p.record(pid, {"status": "persisted"}, user_id=phantom)
    assert not p.record(pid, {"status": "persisted",
                              "episode_uuid": phantom}, user_id="owner")
    assert p.get(pid, user_id="owner") is None


@pytest.mark.parametrize("err", ["...", "---", "$", "€"] + VIRAMAS +
                         ["\u20dd", "\ufe0f"])
def test_phantom_error_refused(err):
    pid = p.new_persist_id("chat")
    assert not p.record(pid, {"status": "failed", "error": err},
                        user_id="owner")


@pytest.mark.parametrize("glyph", VIRAMAS + ["\u20dd", "\ufe0f"])
def test_invisible_glyph_stripped_from_real_error(glyph):
    pid = p.new_persist_id("chat")
    assert p.record(pid, {"status": "failed",
                          "error": f"disk full{glyph}"}, user_id="owner")
    assert p.get(pid, user_id="owner")["error"] == "disk full"


def test_legitimate_visible_forms_kept():
    # $100 has a digit base, ☀ is So, café/Велан are letters, ❤️ keeps
    # its variation selector after a symbol base.
    assert p.record("chat:☀", {"status": "persisted",
                               "episode_uuid": "$100"}, user_id="Велан")
    pid = p.new_persist_id("chat")
    assert p.record(pid, {"status": "failed",
                          "error": "café ❤️ $100 failed"}, user_id="owner")
    assert p.get(pid, user_id="owner")["error"] == "café ❤️ $100 failed"
