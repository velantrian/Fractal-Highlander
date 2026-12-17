"""Centre: Coptic/Lisu/Osage look-alikes in mixed-script identifiers.

_CONFUSABLE_SCRIPTS covered Latin/Cyrillic/Greek/Armenian/Georgian/
Cherokee, but three more scripts are built from Latin/Greek-shaped
letters: Coptic (Greek-derived, small alfa/eie/o render as a/e/o),
Lisu (letters are Latin-capital look-alikes) and Osage (Latin-shaped
capital/small pairs). "vel" + Coptic alfa + "n" therefore minted a
parallel owner partition beside "velan", "summ" + Coptic alfa + "ry"
silently rerouted to the expensive chat model, and "gpt-" + Coptic o
silently lost reasoning handling -- exactly the silent-twin class the
mixed-script guard exists to refuse. Pure identifiers in any one of
these scripts stay valid, as do mixes with scripts that carry no
Latin look-alikes (Han, Devanagari).
"""
import pytest

from core.instance import get_instance_user_id
from core.model_policy import default_model_for_context, is_reasoning_model
from core.text_utils import is_mixed_script_identifier

# One Latin/Greek-shaped letter per newly covered script, plus a
# capital form where the script has case.
LOOKALIKES = [
    "ⲁ",  # COPTIC SMALL LETTER ALFA ~ a
    "ⲉ",  # COPTIC SMALL LETTER EIE ~ e
    "ⲟ",  # COPTIC SMALL LETTER O ~ o
    "Ⲁ",  # COPTIC CAPITAL LETTER ALFA ~ A
    "ꓮ",  # LISU LETTER A ~ A
    "ꓭ",  # LISU LETTER GHA ~ B-shaped
    "𐓘",  # OSAGE SMALL LETTER A ~ a
    "𐒰",  # OSAGE CAPITAL LETTER A ~ A
]


@pytest.mark.parametrize("glyph", LOOKALIKES)
def test_lookalike_mixed_with_latin_is_refused(glyph):
    assert is_mixed_script_identifier("vel" + glyph + "n") is True
    assert is_mixed_script_identifier(glyph + "velan") is True
    # Mixed with Cyrillic is the same twin class.
    assert is_mixed_script_identifier("вел" + glyph + "н") is True


@pytest.mark.parametrize("glyph", LOOKALIKES)
def test_lookalike_owner_id_is_refused(monkeypatch, glyph):
    monkeypatch.setenv("FRACTAL_USER_ID", "vel" + glyph + "n")
    with pytest.raises(RuntimeError):
        get_instance_user_id()


def test_lookalike_model_routing_is_refused_loudly():
    # Silent reroute / silent reasoning loss become a loud refusal.
    with pytest.raises(ValueError):
        default_model_for_context("summⲁry")
    with pytest.raises(ValueError):
        default_model_for_context("summꓮry")
    with pytest.raises(ValueError):
        is_reasoning_model("gpt-ⲟ")
    with pytest.raises(ValueError):
        is_reasoning_model("gpt-𐓘")


def test_pure_single_script_ids_stay_valid(monkeypatch):
    for pure in ("ⲁⲉⲟ", "ꓮꓭꓒ", "𐓘𐓙𐓚", "velan", "велан", "café"):
        assert is_mixed_script_identifier(pure) is False
    monkeypatch.setenv("FRACTAL_USER_ID", "ⲁⲉⲟ")
    assert get_instance_user_id() == "ⲁⲉⲟ"


def test_scripts_without_latin_lookalikes_stay_unrestricted():
    # Han / Devanagari mixes were never restricted and stay legal:
    # their letters do not render as Latin twins.
    assert is_mixed_script_identifier("velan中") is False
    assert is_mixed_script_identifier("velअn") is False
    assert default_model_for_context("summary") == "gpt-5.6-luna"
    assert is_reasoning_model("gpt-5") is True
