"""Chat persistence currency/math phantom identity hardening.

_require_id counted every S category as a visible base, so a bare
"$"/"€" (Sc), "+" (Sm) or "^" (Sk) attested a phantom user /
conversation / turn uuid — an identity with no letter, number or
pictograph in it, exactly like the punctuation-only ids already
refused. Fake driver only: pins validation before any write.
"""
import asyncio

import pytest

from core import chat_persistence as cp


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, records=None):
        self.records = records or []
        self.calls = []

    async def execute_query(self, cypher, **kw):
        self.calls.append((cypher, kw))
        return _Res(self.records)


class _G:
    def __init__(self, records=None):
        self.driver = _Driver(records)


def run(coro):
    return asyncio.run(coro)


# Sc currency, Sm math, Sk modifier symbols: visible glyphs, but no
# letter/number/So base — a phantom identity, not a name.
PHANTOMS = ["$", "€", "£", "¥", "+", "=", "<", ">", "^", "`", "´", "¨",
            "$€", "+^", "$+", "€£"]


@pytest.mark.parametrize("bad", PHANTOMS)
def test_currency_phantom_user_refused_before_write(bad):
    g = _G([{"turn_index": 1}])
    with pytest.raises(ValueError):
        run(cp.allocate_turn_index(g, bad, "c"))
    assert g.driver.calls == []


@pytest.mark.parametrize("bad", PHANTOMS)
def test_currency_phantom_conversation_refused_before_read(bad):
    g = _G([{"turn_count": 1}])
    with pytest.raises(ValueError):
        run(cp.get_conversation_turn_count(g, "u", bad))
    assert g.driver.calls == []


@pytest.mark.parametrize("bad", PHANTOMS[:6])
def test_currency_phantom_turn_and_summary_uuid_refused(bad):
    g = _G([{"updated": 1}])
    with pytest.raises(ValueError):
        run(cp.mark_turns_summarized(g, turn_uuids=[bad],
                                     summary_uuid="s-1"))
    assert g.driver.calls == []
    g = _G([{"updated": 1}])
    with pytest.raises(ValueError):
        run(cp.mark_turns_summarized(g, turn_uuids=["t-1"],
                                     summary_uuid=bad))
    assert g.driver.calls == []


def test_window_drops_currency_phantom_uuid_row():
    rows = [{"uuid": "$", "content": "forged", "turn_index": 1},
            {"uuid": "turn-2", "content": "honest", "turn_index": 2}]
    turns = run(cp.fetch_persisted_turn_window(
        _G(rows), user_id="u", conversation_id="c", end_turn_index=2,
        window_size=2, wait_timeout=0))
    # Honestly incomplete: the phantom-uuid row is not a summary source.
    assert turns == [{"uuid": "turn-2", "content": "honest",
                      "turn_index": 2}]


@pytest.mark.parametrize("good", ["$100", "100€", "☀", "café", "Велан",
                                  "42", "u-1", "owner\u093e", "a+b"])
def test_real_visible_base_still_accepted(good):
    g = _G([{"turn_index": 1}])
    assert run(cp.allocate_turn_index(g, good, "c")) == 1
