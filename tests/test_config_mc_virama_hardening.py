"""Config: Mc-virama / musical-stem twins in identities and secrets.

Probed 2026-12-15 ~23:20 CET: config lagged instance/authorship/
read_receipts -- all nine Mc viramas passed _clean_required/_clean_secret,
so "personal"+virama minted a parallel memory scope, "gpt-5"+virama a
twin model name, "neo4j"+virama twin db user/database identities, and a
virama-suffixed secret attested as the configured credential. A bare
"$" (Sc) also attested a phantom model/user with no visible base.
"""

import pytest
from pydantic import ValidationError

from core.config import DatabaseSettings, LLMSettings, MemorySettings

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_group_id_virama_twin_refused(glyph):
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id="personal" + glyph)
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id="pers" + glyph + "onal")


@pytest.mark.parametrize("glyph", VIRAMAS)
@pytest.mark.parametrize("field", ["openai_model", "graphiti_openai_model",
                                   "graphiti_openai_small_model",
                                   "embedding_model"])
def test_model_virama_twin_refused(glyph, field):
    with pytest.raises(ValidationError):
        LLMSettings(**{field: "gpt-5" + glyph})


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_db_identity_virama_twin_refused(glyph):
    with pytest.raises(ValidationError):
        DatabaseSettings(neo4j_user="neo4j" + glyph)
    with pytest.raises(ValidationError):
        DatabaseSettings(neo4j_database="neo4j" + glyph)


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_secret_virama_twin_refused(glyph):
    secret = "sk-" + "live" + glyph
    with pytest.raises(ValidationError):
        DatabaseSettings(neo4j_password=secret)
    with pytest.raises(ValidationError):
        LLMSettings(openai_api_key=secret)


@pytest.mark.parametrize("glyph", VIRAMAS)
def test_virama_only_values_refused(glyph):
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id=glyph)
    with pytest.raises(ValidationError):
        LLMSettings(openai_model=glyph)
    with pytest.raises(ValidationError):
        DatabaseSettings(neo4j_user=glyph)
    with pytest.raises(ValidationError):
        DatabaseSettings(neo4j_password=glyph)


@pytest.mark.parametrize("value", ["$", "+", "=", "$+"])
def test_symbol_only_identity_refused(value):
    with pytest.raises(ValidationError):
        LLMSettings(openai_model=value)
    with pytest.raises(ValidationError):
        DatabaseSettings(neo4j_user=value)
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id=value)


def test_honest_values_still_legal():
    # Visible Mc vowel sign (U+093E) is real orthography, not a virama.
    assert LLMSettings(
        openai_model="model\u0915\u093e").openai_model == "model\u0915\u093e"
    assert LLMSettings(openai_model="gpt-5").openai_model == "gpt-5"
    assert MemorySettings(
        personal_group_id="личное").personal_group_id == "личное"
    assert MemorySettings(
        personal_group_id="personal🧠").personal_group_id == "personal🧠"
    assert DatabaseSettings(neo4j_user="neo4j").neo4j_user == "neo4j"
    # Symbol inside a real name, and symbol-only passphrase, stay legal.
    assert LLMSettings(openai_model="gpt$5").openai_model == "gpt$5"
    assert DatabaseSettings(
        neo4j_password="!!!@@@").neo4j_password.get_secret_value() == "!!!@@@"
