"""Doctor/model_policy separator+dot twins must agree.

Probed 2026-12-16: memory_doctor attested "clean" model names that
model_policy refuses loudly -- dash twins ("gpt"+U+2010+"5"), dot
twins ("gpt"+U+00B7+"5", hyphenation point, dot/bullet operators,
katakana middle dot), slash twins and quote twins all rendered as
the honest separator while naming a different model, so a mutated
config attested model_policy "ok" over a name the runtime rejects.
The modifier-letter twins (U+02CD low macron = underscore twin,
U+02BC/U+02B9 apostrophe/prime twins) passed BOTH surfaces: they
sit above the latin-lookalike bucket and are Lm, not punctuation,
so neither the category rule nor the mixed-script guard saw them.
Refuse the twin, never canonicalise it; honest ASCII separators,
provider prefixes and real modifier letters (okina) stay legal.
"""
import pytest

from core.memory_doctor import _is_clean_model_name
from core.model_policy import default_model_for_context, is_reasoning_model
from core.text_utils import IDENTIFIER_SEPARATOR_LOOKALIKES

# Twins model_policy already refused while the doctor attested clean.
DOCTOR_GAP_TWINS = (
    "\u2010\u2012\u2013\u2014\u2015\u2212\u2043"      # dash/minus
    "\u2018\u2019\u2032"                            # quote/prime
    "\u00b7\u2027\u22c5\u2219\u2022\u2e31\u2e33"    # dot/bullet
    "\u30fb"                                        # katakana middle dot
    "\u2044\u2215\u29f5"                            # slash twins
)
# Modifier-letter twins that passed both surfaces.
LM_TWINS = "\u02cd\u02bc\u02b9"


@pytest.mark.parametrize("twin", sorted(DOCTOR_GAP_TWINS))
def test_doctor_refuses_separator_dot_twins(twin):
    assert _is_clean_model_name(f"gpt{twin}5") is False
    with pytest.raises(ValueError):
        is_reasoning_model(f"gpt{twin}5")


@pytest.mark.parametrize("twin", sorted(LM_TWINS))
def test_modifier_letter_twins_refused_everywhere(twin):
    assert twin in IDENTIFIER_SEPARATOR_LOOKALIKES
    assert _is_clean_model_name(f"gpt{twin}5") is False
    with pytest.raises(ValueError):
        is_reasoning_model(f"gpt{twin}5")
    with pytest.raises(ValueError):
        default_model_for_context(f"summary{twin}")


@pytest.mark.parametrize("twin", sorted(IDENTIFIER_SEPARATOR_LOOKALIKES))
def test_every_separator_twin_refused_by_doctor_and_policy(twin):
    assert _is_clean_model_name(f"gpt{twin}5") is False
    with pytest.raises(ValueError):
        is_reasoning_model(f"gpt{twin}5")


def test_honest_spellings_stay_legal():
    for name in ("gpt-5.6-terra", "openai/gpt-5", "command-r+",
                 "gpt_5", "o3_mini", "model:free", "a@b", "~gpt"):
        assert _is_clean_model_name(name) is True, name
        is_reasoning_model(name)  # must not raise
    # Real modifier letter (Hawaiian okina) is orthography, not a twin.
    assert _is_clean_model_name("\u02bbokina") is True
    is_reasoning_model("\u02bbokina")
    # Emoji suffix stays legal in the doctor (existing policy).
    assert _is_clean_model_name("gpt-5\U0001F680") is True
    assert default_model_for_context("summary")
