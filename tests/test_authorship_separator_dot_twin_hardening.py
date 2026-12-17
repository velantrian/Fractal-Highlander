"""Authorship ids must refuse separator/dot look-alike twins.

Central registries (IDENTIFIER_SEPARATOR_LOOKALIKES /
has_identifier_dot_lookalike) already guard config/identity/instance/
observer/provenance/gateway, but core.authorship never imported them:
"owner"+U+2010+"x" minted a parallel author beside "owner-x", and
"owner"+U+00B7+"x" a parallel author beside "owner.x" (probed
2026-12-16). Honest ASCII separators and native dot orthography
(Catalan l·l) stay legal; refusal, never folding onto another id.
"""

import pytest

from core.authorship import _clean_id
from core.text_utils import IDENTIFIER_SEPARATOR_LOOKALIKES

DOT_TWINS = ["\u00b7", "\u2022", "\u22c5", "\u2219", "\u2027",
             "\u30fb"]


@pytest.mark.parametrize("twin", sorted(IDENTIFIER_SEPARATOR_LOOKALIKES))
@pytest.mark.parametrize("field", ["user_id", "episode_uuid"])
def test_separator_twin_refused(twin, field):
    with pytest.raises(ValueError):
        _clean_id(f"owner{twin}x", field)


@pytest.mark.parametrize("twin", DOT_TWINS)
@pytest.mark.parametrize("field", ["user_id", "episode_uuid"])
def test_dot_twin_refused(twin, field):
    with pytest.raises(ValueError):
        _clean_id(f"owner{twin}x", field)


@pytest.mark.parametrize("honest", [
    "owner-x", "owner_x", "owner.x", "owner'x", "owner:x",
    "owner@x", "ep-123_abc.def", "velan", "велан",
    "col\u00b7lectiu",  # Catalan ela geminada is orthography
])
def test_honest_ids_stay_legal(honest):
    assert _clean_id(honest, "user_id") == honest
