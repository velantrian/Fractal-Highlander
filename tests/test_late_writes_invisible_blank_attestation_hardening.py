"""Late-write fence, third pass: invisible/blank twins and lying attestation.

Blank/private-use/noncharacter glyphs made a parallel group that reads as
the real one ("personal"+U+2800), punctuation-only ids attested an identity
nothing can settle by, and a str-subclass row id with a lying __eq__
attested settlement/recording of an attempt the update never touched.
Diagnostics likewise accepted a forged kind, blank state and bidi
attempted_at. Invented values only.
"""
from types import SimpleNamespace as NS

import pytest

from core import late_writes as lw


class _Driver:
    def __init__(self, seq):
        self.seq = list(seq)

    async def execute_query(self, cypher, **params):
        return NS(records=self.seq.pop(0) if self.seq else [])


def _g(seq):
    return NS(driver=_Driver(seq))


class _EvilStr(str):
    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False

    __hash__ = str.__hash__


@pytest.mark.parametrize("glyph", [
    "\u2800",       # braille blank
    "\ufffc",       # object replacement
    "\ue000",       # private use (Co)
    "\U000f0000",   # private use, astral plane
    "\ufdd0",       # noncharacter (Cn)
    "\ufffe",       # noncharacter (Cn)
    "\u115f",       # Hangul choseong filler
    "\u1160",       # Hangul jungseong filler
    "\uffa0",       # halfwidth filler
])
def test_require_id_refuses_invisible_blank_twins(glyph):
    with pytest.raises(ValueError):
        lw._require_id("personal" + glyph, "group_id")
    with pytest.raises(ValueError):
        lw._require_id(glyph, "group_id")
    assert lw._require_id("personal", "group_id") == "personal"


@pytest.mark.parametrize("bad", ["///", "...", "---", "___", "*", "·"])
def test_require_id_refuses_punctuation_only(bad):
    with pytest.raises(ValueError):
        lw._require_id(bad, "group_id")
    assert lw._require_id("g-1", "group_id") == "g-1"


@pytest.mark.asyncio
async def test_settle_and_record_refuse_lying_row_id():
    assert await lw.settle_chat_write_attempt(
        _g([[{"id": _EvilStr("totally-other")}]]), "attempt-1") is False
    assert await lw.record_chat_attempt_episode(
        _g([[{"id": _EvilStr("totally-other")}]]), "attempt-1", "ep-1") is False
    assert await lw.settle_chat_write_attempt(
        _g([[{"id": "attempt-1"}]]), "attempt-1") is True


@pytest.mark.asyncio
async def test_rows_refuse_forged_key():
    class ForgedKey(str):
        def __hash__(self):
            return hash("id")

        def __eq__(self, other):
            return True

    with pytest.raises(ValueError):
        await lw.settle_chat_write_attempt(
            _g([[{ForgedKey("bogus"): "attempt-1"}]]), "attempt-1")


@pytest.mark.asyncio
async def test_list_unsettled_refuses_forged_kind_blank_state_bidi_time():
    base = {"kind": "chat", "key": "k1", "group_id": "g1", "state": "OPEN",
            "episode_uuid": None, "attempted_at": "2026-12-15", "events": []}
    for patch in ({"kind": _EvilStr("bogus")},
                  {"state": "OPEN\u2800"},
                  {"state": "OPEN\ue000"},
                  {"attempted_at": "2026\u202eFAKE"},
                  {"attempted_at": "2026\ufdd0"}):
        row = {**base, **patch}
        with pytest.raises(ValueError):
            await lw.list_unsettled_writes(_g([[row], []]))
    out = await lw.list_unsettled_writes(_g([[base], []]))
    assert out[0]["kind"] == "chat" and out[0]["key"] == "k1"
