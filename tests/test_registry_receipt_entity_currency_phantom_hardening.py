"""Currency/math phantoms + musical-stem twins in registry/receipt/entity.

task_registry, read_receipts and custom_entities kept the pre-wave
table: a bare «$»/«€»/«+»/«^» (every S category counted as a visible
base) attested a phantom log category, receipt owner/source and entity
identity, while the prose side of custom_entities already refused the
same phantoms. Their Mc-virama sets also stopped at seven, so the
musical stems U+1D165/U+1D16D minted invisible twins in task labels
and entity identity/prose. Delivered receipt text is prose, not
identity: «$»/«...» shown to a client stays attestable there.
"""
import pytest

from core.custom_entities import _identity, _prose
from core.read_receipts import _clean_id, _has_visible_text
from core.task_registry import _clean_label, _sanitize_name

VIRAMAS = "\ua953\ua9c0\U000111c0\U00011235\U0001134d\U000116b6\U0001193d\U0001d165\U0001d16d"
PHANTOMS = ["$", "€", "£", "+", "^", "~", "|"]


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_task_category_phantom_refused(phantom):
    assert _clean_label(phantom) == ""
    assert _sanitize_name(phantom) == "background-task"


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_receipt_identity_phantom_refused(phantom):
    assert _clean_id(phantom) is None


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_entity_identity_phantom_refused(phantom):
    with pytest.raises(ValueError):
        _identity(phantom)


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_virama_twin_refused_everywhere(v):
    assert _clean_label("verify" + v) == "verify_"
    assert _clean_label(v) == ""
    assert _clean_id("owner" + v) is None
    with pytest.raises(ValueError):
        _identity("method" + v)
    with pytest.raises(ValueError):
        _prose("real" + v + " text")


@pytest.mark.parametrize(
    "legal", ["owner", "velan-1", "$100", "100€", "☀", "Велан",
              "café", "का", "42", "❤"]
)
def test_legal_identities_kept(legal):
    assert _clean_label(legal) == legal
    assert _clean_id(legal) == legal
    assert _identity(legal) == legal


def test_delivered_receipt_text_is_prose_not_identity():
    # What the client was shown may legitimately be «$» or «...»;
    # only the identity surfaces above refuse bare symbols.
    assert _has_visible_text("$")
    assert _has_visible_text("...")
    assert not _has_visible_text("\U0001d165")
