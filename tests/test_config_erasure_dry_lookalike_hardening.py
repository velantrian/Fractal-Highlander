"""Path/bracket look-alikes on the last two identifier surfaces.

config identity (group ids partition memory) and erasure_dry_run
_inert_id (report group/uuid) checked only ASCII slash/backslash:
"personal"+U+2044+"x" minted a path-like parallel scope in config and
hid a flagged episode under a look-alike group in the dry-run report;
U+3010/U+3011 forged a rendered "[personal]" header. ASCII [] likewise.
"""
import pytest

from core.config import MemorySettings
from core.erasure_dry_run import _inert_id
from core.text_utils import IDENTIFIER_PATH_BRACKET_LOOKALIKES

LOOKALIKES = sorted(IDENTIFIER_PATH_BRACKET_LOOKALIKES)


@pytest.mark.parametrize("ch", LOOKALIKES)
def test_lookalike_refused_in_config_and_dry_run(ch):
    ident = "personal" + ch + "x"
    with pytest.raises(ValueError):
        MemorySettings(personal_group_id=ident)
    assert _inert_id(ident) is None


@pytest.mark.parametrize("ident", ["personal[x]", "personal]", "[personal"])
def test_ascii_brackets_refused(ident):
    with pytest.raises(ValueError):
        MemorySettings(personal_group_id=ident)
    assert _inert_id(ident) is None


@pytest.mark.parametrize("ident", [
    "personal", "personal-1", "personal_1", "personal.1",
    "owner@home", "\u0432\u0435\u043b\u0430\u043d",
])
def test_honest_ids_stay_legal(ident):
    assert MemorySettings(personal_group_id=ident).personal_group_id == ident
    assert _inert_id(ident) == ident
