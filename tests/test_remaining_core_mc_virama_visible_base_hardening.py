"""Mc-virama twins + currency phantoms in the remaining core identity surfaces.

chat_persistence / ingest_atomicity / derived_graph / memory_ops kept the
pre-wave table: a bare «$»/«€»/«+» (every S category counted as a visible
base) attested a phantom user/conversation/claim/label identity, a free
derived-graph label or memory source_description «method»+virama minted a
twin rendering as the honest label, and «chat<virama>_turn» evaded the
memory_ops trust-marker canonicalisation, so a chat-derived episode could
respell its own kind past the correction-authority guard.
"""
import pytest

from core.chat_persistence import _require_id as chat_id
from core.derived_graph import _label
from core.ingest_atomicity import _clean_id as ingest_id, claim_key
from core.memory_ops import (
    _canon_marker, _clean_id as mem_id, _clean_label as mem_label,
    _has_visible, _stored_id,
)

VIRAMAS = "\ua953\ua9c0\U000111c0\U00011235\U0001134d\U000116b6\U0001193d\U0001d165\U0001d16d"
PHANTOMS = ["$", "€", "£", "+", "^", "~"]


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_chat_currency_phantom_id_refused(phantom):
    with pytest.raises(ValueError):
        chat_id(phantom, "user_id")


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_ingest_currency_phantom_refused(phantom):
    with pytest.raises(ValueError):
        ingest_id(phantom, "user_id")
    with pytest.raises(ValueError):
        claim_key(phantom, "fp-1")
    with pytest.raises(ValueError):
        claim_key("personal", phantom)


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_derived_currency_phantom_label_refused(phantom):
    with pytest.raises(ValueError):
        _label(phantom, "method")
    with pytest.raises(ValueError):
        _label(phantom, "node", identifier=True)


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_memory_ops_currency_phantom_refused(phantom):
    with pytest.raises(ValueError):
        mem_id(phantom, "user_id")
    with pytest.raises(ValueError):
        mem_label(phantom, "source_description")
    assert _stored_id(phantom) is None
    assert not _has_visible(phantom)


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_derived_free_label_virama_twin_refused(v):
    with pytest.raises(ValueError):
        _label("method" + v, "method")
    with pytest.raises(ValueError):
        _label("rain" + v, "confounder")


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_memory_ops_label_virama_twin_refused(v):
    with pytest.raises(ValueError):
        mem_label("chat" + v, "source_description")


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_memory_ops_chat_marker_virama_split_still_chat(v):
    assert _canon_marker("chat" + v + "_turn") == "chat_turn"
    assert _canon_marker("chat_turn" + v) == "chat_turn"


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_identity_virama_twins_still_refused(v):
    with pytest.raises(ValueError):
        chat_id("owner" + v, "user_id")
    with pytest.raises(ValueError):
        ingest_id("owner" + v, "user_id")
    with pytest.raises(ValueError):
        mem_id("owner" + v, "user_id")
    assert _stored_id("owner" + v) is None


@pytest.mark.parametrize("legal", ["owner", "velan-1", "$100", "100€", "☀",
                                   "Велан", "café", "का", "42"])
def test_legal_identities_kept(legal):
    assert chat_id(legal, "user_id") == legal
    assert ingest_id(legal, "user_id") == legal
    assert mem_id(legal, "user_id") == legal
    assert _stored_id(legal) == legal
    assert _label(legal, "method") == legal
    assert mem_label(legal, "source_description") == legal
    assert _has_visible(legal)


def test_legal_claim_and_marker_kept():
    assert claim_key("personal", "fp-1") == "personal:fp-1"
    assert _canon_marker("Chat_Turn") == "chat_turn"
    assert _canon_marker("knowledge") == "knowledge"
