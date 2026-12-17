"""Config: invisible/blank glyph twins in group ids, models, secrets.

Probed 2026-12-15: braille-blank / private-use Co / noncharacter Cn /
object-replacement / CGJ / Khmer-filler suffixes passed _clean_required,
so "personal\\u2800" minted a parallel memory partition rendering as
"personal", "gpt\\u2800" silently rerouted model policy, invisible-only
group/model/user values attested, and an invisible-only secret counted
as present. Hangul fillers were refused for group ids only incidentally
by the mixed-script check and passed model names outright.
"""

import pytest
from pydantic import ValidationError

from core.config import DatabaseSettings, LLMSettings, MemorySettings

BLANKS = ["\u2800", "\ue000", "\ufdd0", "\u3164", "\u115f", "\u1160",
          "\u17b4", "\u17b5", "\ufffc", "\uffa0", "\u034f"]


@pytest.mark.parametrize("glyph", BLANKS)
def test_group_id_invisible_twin_refused(glyph):
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id="personal" + glyph)


@pytest.mark.parametrize("glyph", BLANKS)
def test_model_invisible_twin_refused(glyph):
    with pytest.raises(ValidationError):
        LLMSettings(openai_model="gpt" + glyph)


@pytest.mark.parametrize("glyph", BLANKS)
def test_secret_invisible_glyph_refused(glyph):
    with pytest.raises(ValidationError):
        DatabaseSettings(neo4j_password="secret" + glyph)
    with pytest.raises(ValidationError):
        LLMSettings(openai_api_key="key" + glyph)


@pytest.mark.parametrize("value", ["\u2800", "\ue000", "\u0301", "\u2800\ue000"])
def test_invisible_only_values_refused(value):
    with pytest.raises(ValidationError):
        MemorySettings(personal_group_id=value)
    with pytest.raises(ValidationError):
        LLMSettings(openai_model=value)
    with pytest.raises(ValidationError):
        DatabaseSettings(neo4j_user=value)
    with pytest.raises(ValidationError):
        DatabaseSettings(neo4j_password=value)


def test_honest_values_still_legal():
    assert MemorySettings(personal_group_id="личное").personal_group_id == "личное"
    assert MemorySettings(
        personal_group_id="personal🧠").personal_group_id == "personal🧠"
    assert LLMSettings(openai_model="gpt-5").openai_model == "gpt-5"
    assert DatabaseSettings(
        neo4j_password="correct horse").neo4j_password.get_secret_value() == "correct horse"
    assert DatabaseSettings(neo4j_password="").neo4j_password.get_secret_value() == ""
