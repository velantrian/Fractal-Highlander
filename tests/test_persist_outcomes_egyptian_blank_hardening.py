"""Egyptian blank / format-Mn twins in persist_outcomes.

The local _BLANK_GLYPHS lacked Egyptian full/half blank
U+13441/U+13442 (Lo) and musical null notehead U+1D159 (So), so
"chat:abc<blank>" minted a parallel registry entry rendering as the
real persist id, "owner<blank>" a parallel owner, a blank-only
suffix/owner/episode attested, and "disk full<blank>" echoed as a
twin error while a blank-only error attested a phantom reason.
Invisible Mn (Mongolian FVS, Egyptian mirror/damaged, Khitan filler)
was already refused in ids but survived inside the error text.
Lost sign U+13443 / real notehead U+1D158 are visible and stay legal.
"""
import pytest

from core import persist_outcomes as p
from tests.support.egyptian import LOST_SIGN

BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
FORMAT_MN = (["\u180b", "\u180c", "\u180d", "\u180f",
              "\U00013440", "\U00016fe4"]
             + [chr(cp) for cp in range(0x13447, 0x13456)])


@pytest.fixture(autouse=True)
def _clean():
    p.clear()
    yield
    p.clear()


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_twin_id_owner_episode_refused(blank):
    assert not p.record(f"chat:abc{blank}", {"status": "persisted"},
                        user_id="owner")
    pid = p.new_persist_id("chat")
    assert not p.record(pid, {"status": "persisted"},
                        user_id=f"owner{blank}")
    assert not p.record(pid, {"status": "persisted",
                              "episode_uuid": f"ep{blank}1"},
                        user_id="owner")
    assert p.get(pid, user_id="owner") is None


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_only_suffix_owner_episode_refused(blank):
    assert not p.record(f"chat:{blank}", {"status": "pending"},
                        user_id="owner")
    pid = p.new_persist_id("chat")
    assert not p.record(pid, {"status": "pending"}, user_id=blank)
    assert not p.record(pid, {"status": "persisted",
                              "episode_uuid": blank}, user_id="owner")


@pytest.mark.parametrize("glyph", BLANKS + FORMAT_MN)
def test_invisible_glyph_stripped_from_real_error(glyph):
    pid = p.new_persist_id("chat")
    assert p.record(pid, {"status": "failed",
                          "error": f"disk full{glyph}"}, user_id="owner")
    assert p.get(pid, user_id="owner")["error"] == "disk full"


@pytest.mark.parametrize("glyph", BLANKS + FORMAT_MN)
def test_invisible_only_error_refused(glyph):
    pid = p.new_persist_id("chat")
    assert not p.record(pid, {"status": "failed", "error": glyph},
                        user_id="owner")


def test_legitimate_visible_forms_kept():
    # Lost sign / real notehead render visibly; café/Велан/$100/☀ and
    # a visible combining accent stay legal.
    assert p.record("chat:☀", {"status": "persisted",
                               "episode_uuid": LOST_SIGN},
                    user_id="Велан")
    pid = p.new_persist_id("chat")
    assert p.record(pid, {"status": "failed",
                          "error": "café \U0001d158 $100 failed"},
                    user_id="owner")
    assert p.get(pid, user_id="owner")["error"] == \
        "café \U0001d158 $100 failed"
