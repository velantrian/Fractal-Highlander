"""Path/bracket look-alikes on migrations + persist_outcomes ids.

The identifier-lookalike waves closed authorship/config/erasure/etc.,
but core/migrations._is_canonical_migration_id and
core/persist_outcomes._clean_id still checked only ASCII slash/
backslash (persist _clean_id not even that): "001"+U+2044+"x.cypher"
ledger-matched as a different migration and re-ran its statements,
U+3010/U+3011 forged a rendered "[001]" header, and a look-alike
user/episode/persist id minted a parallel registry identity.
ASCII [] likewise on both surfaces.
"""
import pytest

from core.migrations import Migration, _is_canonical_migration_id
from core.persist_outcomes import _clean_id, _clean_persist_id
from core.text_utils import IDENTIFIER_PATH_BRACKET_LOOKALIKES

LOOKALIKES = sorted(IDENTIFIER_PATH_BRACKET_LOOKALIKES)


@pytest.mark.parametrize("ch", LOOKALIKES)
def test_lookalike_refused_in_migration_and_persist_ids(ch):
    assert not _is_canonical_migration_id("001" + ch + "x.cypher")
    with pytest.raises(ValueError):
        Migration("001" + ch + "x.cypher", "abc123", ["CREATE (n)"])
    assert _clean_id("owner" + ch + "x") is None
    assert _clean_persist_id("chat:ab" + ch + "cd") is None


@pytest.mark.parametrize(
    "ident", ["001[evil].cypher", "001].cypher", "[001.cypher"])
def test_ascii_brackets_refused_in_migration_id(ident):
    assert not _is_canonical_migration_id(ident)


@pytest.mark.parametrize(
    "ident", ["owner[evil]", "owner]", "[owner", "a/b", "a\\b"])
def test_ascii_brackets_and_path_refused_in_persist_clean_id(ident):
    assert _clean_id(ident) is None


def test_honest_ids_stay_legal():
    assert _is_canonical_migration_id("001_init.cypher")
    assert _is_canonical_migration_id("002-add-index.cypher")
    mig = Migration("001_init.cypher", "abc123", ["CREATE (n)"])
    assert mig.migration_id == "001_init.cypher"
    assert _clean_id("owner@home") == "owner@home"
    assert _clean_id("владелец") == "владелец"
    assert _clean_persist_id("chat:0123abcd") == "chat:0123abcd"
