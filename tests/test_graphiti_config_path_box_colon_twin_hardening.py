"""Path/box/colon twins at the Graphiti client + config identity boundary.

core/graphiti_client._clean_identity_field refused invisible twins but
accepted every central-registry look-alike (probed 2026-12-16: all 58
path/bracket + 170 box + 27 colon glyphs, 759/759 placements): a URI
"bolt<U+2236>//host" or "bolt:/<U+2044>host" renders as the honest
endpoint yet digests as a parallel database identity, and user
"neo4j<U+2500>x" renders as a dash-joined account. Config canonicalises
the URI (host ASCII), but neo4j_user/neo4j_database went through
_clean_required without identity checks, so the same twins minted a
parallel user/database there too. Both layers now refuse the three
central registries; honest ASCII ":", "/", "[]" (IPv6), "@", "-", "_",
"." and a spaced user name stay legal. Password is a credential, not an
identity spelling, and is untouched.
"""
import pytest

from core.config import DatabaseSettings
from core.graphiti_client import _clean_identity_field
from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
)

TWINS = sorted(
    IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | MODEL_SEPARATOR_BOX_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
)


@pytest.mark.parametrize("glyph", TWINS)
def test_client_uri_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_identity_field(
            "bolt" + glyph + "//host:7687", what="uri", max_chars=2048)


@pytest.mark.parametrize("glyph", TWINS)
def test_client_user_twin_refused(glyph):
    with pytest.raises(ValueError):
        _clean_identity_field(
            "neo4j" + glyph + "x", what="user", max_chars=512)


@pytest.mark.parametrize("glyph", TWINS)
def test_config_user_twin_refused(glyph):
    with pytest.raises(ValueError):
        DatabaseSettings(_env_file=None, neo4j_user="neo4j" + glyph + "x")


@pytest.mark.parametrize("glyph", TWINS)
def test_config_database_twin_refused(glyph):
    with pytest.raises(ValueError):
        DatabaseSettings(_env_file=None, neo4j_database="db" + glyph + "x")


@pytest.mark.parametrize("value", [
    "bolt://localhost:7687",
    "neo4j+s://db.example.com:7687",
    "bolt://[::1]:7687",
    "neo4j",
    "user@example.com",
    "org.model-v2",
])
def test_client_honest_identity_stays_legal(value):
    assert _clean_identity_field(value, what="uri", max_chars=2048) == value


def test_config_honest_names_stay_legal():
    settings = DatabaseSettings(
        _env_file=None, neo4j_user="user name", neo4j_database="my-db_1")
    assert settings.neo4j_user == "user name"
    assert settings.neo4j_database == "my-db_1"
    settings = DatabaseSettings(
        _env_file=None, neo4j_user="user@example.com")
    assert settings.neo4j_user == "user@example.com"
