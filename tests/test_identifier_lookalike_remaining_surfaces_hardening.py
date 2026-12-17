"""Path/bracket look-alikes on identifier surfaces the first wave missed.

identity/instance/observer refuse IDENTIFIER_PATH_BRACKET_LOOKALIKES, but
authorship, provenance_persistence, dedupe_review, recall_telemetry and
memory_lifecycle still checked only ASCII slash/backslash/brackets:
"owner" + U+2044 + "admin" minted a path-like author/provenance/telemetry
identity and U+3010/U+3011 forged a rendered "[owner]" header there.
"""
import pytest

from core import authorship, dedupe_review, memory_lifecycle
from core import provenance_persistence, recall_telemetry
from core.text_utils import IDENTIFIER_PATH_BRACKET_LOOKALIKES

LOOKALIKES = sorted(IDENTIFIER_PATH_BRACKET_LOOKALIKES)


@pytest.mark.parametrize("ch", LOOKALIKES)
def test_lookalike_refused_on_remaining_id_surfaces(ch):
    ident = "owner" + ch + "admin"
    with pytest.raises(ValueError):
        authorship._clean_id(ident, "user_id")
    with pytest.raises(ValueError):
        provenance_persistence._label(ident, "provenance_id", identifier=True)
    with pytest.raises(ValueError):
        recall_telemetry._clean_id(ident, "user_id")
    assert dedupe_review._clean_id(ident) is None
    assert memory_lifecycle._clean_candidate_uuid(ident) is None


@pytest.mark.parametrize("ident", [
    "owner", "owner-1", "owner_1", "owner.1", "owner@home",
    "prov:kind:abc123", "\u0432\u0435\u043b\u0430\u043d",
])
def test_honest_ids_stay_legal(ident):
    assert authorship._clean_id(ident, "user_id") == ident
    assert provenance_persistence._label(
        ident, "provenance_id", identifier=True) == ident
    assert recall_telemetry._clean_id(ident, "user_id") == ident
    assert dedupe_review._clean_id(ident) == ident
    assert memory_lifecycle._clean_candidate_uuid(ident) == ident
