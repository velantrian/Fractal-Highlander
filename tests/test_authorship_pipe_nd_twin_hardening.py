"""Authorship id pipe/backslash twins and non-ASCII decimal digits.

Probed 2026-12-16: _clean_id accepted all 11
IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES glyphs ("owner"+U+00A6+"x" renders
as the honest "owner|x" while minting a parallel author/episode) and
580 non-ASCII Nd digits ("owner"+U+0661 beside "owner1"), while
instance/gateway/provenance already refuse both classes. ASCII "|",
ASCII digits and honest single-script ids stay legal.
"""
import pytest

from core.authorship import _clean_id
from core.text_utils import IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES

ND_SAMPLES = (
    "\u0661",        # Arabic-Indic one
    "\u06f1",        # Extended Arabic-Indic one
    "\u0967",        # Devanagari one
    "\uff11",        # fullwidth one (also NFKC-unstable)
    "\U0001d7d9",    # mathematical double-struck one
    "\U000104a1",    # Osmanya one
)


@pytest.mark.parametrize("twin", sorted(IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES))
@pytest.mark.parametrize("field", ("user_id", "episode_uuid"))
def test_pipe_backslash_twins_refused(twin, field):
    with pytest.raises(ValueError):
        _clean_id(f"owner{twin}x", field)
    with pytest.raises(ValueError):
        _clean_id(f"owner{twin}", field)


@pytest.mark.parametrize("digit", ND_SAMPLES)
@pytest.mark.parametrize("field", ("user_id", "episode_uuid"))
def test_non_ascii_decimal_digits_refused(digit, field):
    with pytest.raises(ValueError):
        _clean_id(f"owner{digit}", field)


def test_honest_ids_stay_legal():
    for honest in ("owner|x", "owner1", "velan", "caf\u00e9",
                   "\u0432\u0435\u043b\u0430\u043d", "owner-x_1.2",
                   "o'neil", "owner:1"):
        assert _clean_id(honest, "user_id") == honest
