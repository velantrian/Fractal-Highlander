"""Path/bracket twins on erasure_scope + highlander_agent identities.

Erasure guard/authorship/ingest/read_receipts/late_writes/settlement/
memory_ops/conversation_buffer refuse ASCII / \\ [] and the central
IDENTIFIER_PATH_BRACKET_LOOKALIKES registry for the same group/user ids.
These two remaining surfaces accepted all 58 look-alikes plus the ASCII
spellings: "personal<U+2044>x" scoped an erasure / minted an agent
source_id, conflict_key or owner_scope rendering as "personal/x", and
U+3010/U+3011 forged "[personal]" — a twin partition the erasure guard
calls inert, so erasing/checking the real id never touches it.
"""
import pytest

from core.erasure_scope import _inert_id
from core.highlander_agent import _clean_identity
from core.text_utils import IDENTIFIER_PATH_BRACKET_LOOKALIKES

LOOKALIKES = sorted(IDENTIFIER_PATH_BRACKET_LOOKALIKES)
ASCII_PATH = ["personal/x", "personal\\x", "[personal]", "personal]",
              "personal[", "/personal", "personal/"]


@pytest.mark.parametrize("glyph", LOOKALIKES)
def test_erasure_scope_refuses_lookalike(glyph):
    assert _inert_id("personal" + glyph + "x") is None


@pytest.mark.parametrize("glyph", LOOKALIKES)
def test_highlander_agent_refuses_lookalike(glyph):
    assert _clean_identity("personal" + glyph + "x") is False


@pytest.mark.parametrize("value", ASCII_PATH)
def test_ascii_path_bracket_refused_everywhere(value):
    assert _inert_id(value) is None
    assert _clean_identity(value) is False


@pytest.mark.parametrize("value", [
    "owner@home", "велан", "org.model-v2", "café",
    "(owner)", "«owner»", "$100", "chat:0123abcd",
    "velan:highlander_dev", "user-1", "personal",
])
def test_honest_ids_stay_legal(value):
    assert _inert_id(value) == value
    assert _clean_identity(value) is True


def test_pipe_id_divergence_is_pinned_strict_on_agent_side():
    # Judgement (2026-12-16, rechecked after the parallel boundary
    # cycle): a literal "|" is an honest separator in erasure_scope,
    # but agent identities refuse it fail-closed because the agent
    # renderer joins/splits contradicted items on " | " — a pipe in a
    # source_id would make item boundaries ambiguous. Strictness in
    # this direction mints no twin partition: erasure can still reach
    # the id, the agent simply never speaks for it. Pin both sides so
    # the divergence is a decision, not drift.
    assert _inert_id("a|b") == "a|b"
    assert _clean_identity("a|b") is False
    assert _clean_identity("velan|x") is False


def test_agent_internal_space_stays_legal():
    # Agent identities historically accept a single internal space;
    # erasure_scope ids are compact by design.
    assert _clean_identity("velan smith") is True
    assert _inert_id("velan smith") is None
