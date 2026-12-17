"""Non-ASCII decimal digits (Nd) must not mint numeric id twins.

Arabic-Indic/Devanagari/Bengali/Thai digits are NFKC-stable yet
Python int()/re \\d parse them as the ASCII number: "ep١٢٣" beside
"ep123", "gpt-٥" beside "gpt-5", "SRC-٠٠١:S١" in the citation
grammar (probed 2026-12-16). Free text keeps honest Arabic digits.
"""
import pytest

from core.text_utils import has_non_ascii_decimal_digit
from core.verifier import _plain_id as verifier_plain_id
from core.gateway import _plain as gateway_plain
from core.access_gate import _plain_id as access_plain_id
from core.observer import _plain, _plain_id as observer_plain_id
from core.model_policy import _reject_dirty
from core.agent_v6 import _plain_label

FOREIGN = ["١٢٣", "१२३", "১২৩", "๑๒๓", "۱۲۳"]  # arabic, devanagari, bengali, thai, persian


@pytest.mark.parametrize("digits", FOREIGN)
def test_helper(digits):
    assert has_non_ascii_decimal_digit("ep" + digits)
    assert not has_non_ascii_decimal_digit("ep123")
    assert not has_non_ascii_decimal_digit("Велан café")


@pytest.mark.parametrize("digits", FOREIGN)
def test_id_validators_refuse(digits):
    twin = "ep" + digits
    assert verifier_plain_id(twin) is False
    with pytest.raises(ValueError):
        gateway_plain(twin, "id")
    with pytest.raises(ValueError):
        access_plain_id(twin, "fact_id")
    with pytest.raises(ValueError):
        observer_plain_id(twin)
    with pytest.raises(ValueError):
        _plain_label(twin, "doc_id")


def test_model_name_twin_refused():
    with pytest.raises(ValueError):
        _reject_dirty("gpt-٥", "model")
    _reject_dirty("gpt-5", "model")  # honest spelling stays


def test_honest_ids_stay():
    assert verifier_plain_id("ep123")
    assert gateway_plain("ep123", "id") == "ep123"
    assert access_plain_id("ep123", "fact_id") == "ep123"
    assert observer_plain_id("ep123") == "ep123"
    assert _plain_label("velan:highlander_dev", "owner_scope")


def test_free_text_keeps_arabic_digits():
    assert "١٢٣" in _plain("العدد ١٢٣ صحيح", 1000)


def test_citation_grammar_ascii_only():
    import core.agent_v6 as a6
    import inspect
    src = inspect.getsource(a6)
    assert r"(SRC-[0-9]{3}):S([0-9]+)" in src
