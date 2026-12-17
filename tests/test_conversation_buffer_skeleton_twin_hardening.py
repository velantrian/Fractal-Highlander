"""Conversation buffer skeleton twins: one owner, one buffer.

Probed 2026-12-16 (HOLES=12): the registry keyed user_id exactly, so
"l1"+"I1", "O0"+"00", Latin "ace"+Cyrillic "асе", "Velan"+"velan"
each minted a parallel buffer rendering as one owner -- history split
across twins and erasing one left the other alive; twin turn_ids
named two turns rendering as one id. Minting a twin now refuses
fail-closed (never merged onto the twin's history), clear removes
twins too, S/5 and Z/2 stay distinct, singleton twin-shaped ids and
exact pair/retry turn_ids stay valid.
"""

import pytest

import core.conversation_buffer as cb

PAIRS = [
    ("l1", "I1"), ("O0", "00"), ("ace", "асе"), ("log1", "logl"),
    ("data_o", "data_0"), ("B1", "В1"), ("H1", "Η1"), ("Velan", "velan"),
]


@pytest.fixture(autouse=True)
def clean_registry():
    cb._conversation_buffers.clear()
    yield
    cb._conversation_buffers.clear()


@pytest.mark.parametrize("pair", PAIRS)
def test_twin_user_id_mint_refused(pair):
    first = cb.get_user_conversation_buffer(pair[0])
    first.add_message("user", "secret history")
    with pytest.raises(ValueError):
        cb.get_user_conversation_buffer(pair[1])
    # The honest exact spelling still resolves to its own buffer.
    assert cb.get_user_conversation_buffer(pair[0]) is first


@pytest.mark.parametrize("pair", PAIRS)
def test_clear_removes_preexisting_twin(pair):
    first = cb.get_user_conversation_buffer(pair[0])
    first.add_message("user", "secret history")
    # Simulate a pre-guard / mutated twin entry.
    twin = cb.ConversationBuffer()
    twin.add_message("user", "twin history")
    cb._conversation_buffers[pair[1]] = twin
    assert cb.clear_user_buffer(pair[0]) == 2
    assert cb._conversation_buffers == {}
    assert len(first.buffer) == 0 and len(twin.buffer) == 0


@pytest.mark.parametrize("pair", PAIRS[:4])
def test_twin_turn_id_refused(pair):
    buf = cb.ConversationBuffer()
    buf.add_message("user", "first", turn_id=pair[0])
    with pytest.raises(ValueError):
        buf.add_message("user", "different", turn_id=pair[1])
    with pytest.raises(ValueError):
        buf.add_message("assistant", "pair half", turn_id=pair[1])


@pytest.mark.parametrize("pair", [("s5", "55"), ("z2", "22"), ("abc", "abd")])
def test_distinct_user_ids_stay_two(pair):
    assert cb.get_user_conversation_buffer(pair[0]) \
        is not cb.get_user_conversation_buffer(pair[1])


def test_singleton_twin_shaped_and_exact_turn_pair():
    buf = cb.get_user_conversation_buffer("асе")
    buf.add_message("user", "hi", turn_id="l1")
    buf.add_message("assistant", "hello", turn_id="l1")
    buf.add_message("user", "hi", turn_id="l1")  # idempotent retry
    assert len(buf.buffer) == 2
    assert cb.clear_user_buffer("асе") == 2
