"""Config group-id mixed latin-lookalike twins.

Probed 2026-12-16: config's own script check derives the script from
the first word of the Unicode name, so every exotic-Latin letter
(IPA alpha U+0251, small capital U+1D00, Latin Extended-C/D/E/G...)
counts as plain "LATIN" and "ɑlice" minted a parallel memory scope
beside "alice" -- while the central is_mixed_script_identifier, used
by identity/instance/model_policy, refuses the same spelling. 8 of 9
latin-lookalike bucket ranges passed config mixed with plain Latin.
Refuse via the central guard; config's stricter own script check
(Han+Latin) and the established pure-block policy stay unchanged.
"""
import pytest

from core.config import MemorySettings
from core.text_utils import is_mixed_script_identifier

# One representative per latin-lookalike bucket range, mixed into a
# plain-Latin group id. Latin Extended-F (U+10780) was already
# refused by the name-based check; it stays in the set as a guard.
MIXED_TWINS = (
    "\u0251lice",        # IPA Extensions
    "\u1d00lice",        # Phonetic Extensions small capital
    "\u1d80lice",        # Phonetic Extensions Supplement
    "\u2184lice",        # reversed c
    "\u2c60lice",        # Latin Extended-C
    "\ua720lice",        # Latin Extended-D
    "\uab30lice",        # Latin Extended-E
    "\U00010780lice",    # Latin Extended-F
    "\U0001df00lice",    # Latin Extended-G
    "vel\u0251n",        # twin in the middle, not only at the head
)


@pytest.mark.parametrize("twin", MIXED_TWINS)
def test_mixed_latin_lookalike_group_ids_refused(twin):
    assert is_mixed_script_identifier(twin) is True
    with pytest.raises(ValueError):
        MemorySettings(personal_group_id=twin)
    with pytest.raises(ValueError):
        MemorySettings(project_group_id=twin)


def test_honest_and_pure_block_group_ids_stay_legal():
    for honest in ("alice", "velan-personal", "велан", "café",
                   "\u1d00\u029f\u026a\u1d04\u1d07",  # pure small caps
                   "\u0251\u0261\u025b"):             # pure IPA block
        assert MemorySettings(
            personal_group_id=honest).personal_group_id == honest


def test_config_stricter_script_check_kept():
    # Central guard leaves Han+Latin unrestricted; config group ids
    # have always refused any script mix and keep doing so.
    assert is_mixed_script_identifier("velan\u4e2d") is False
    with pytest.raises(ValueError):
        MemorySettings(personal_group_id="velan\u4e2d")
