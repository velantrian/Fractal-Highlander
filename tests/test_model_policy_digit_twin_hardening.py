"""Letter twins of the reasoning-family digits themselves.

Tone-five ƽ renders as 5, ezh ʒ/ƹ as 3, iota ɩ / dotless ı as 1.
"gpt-ƽ" and "oƷ" are NFKC-stable Latin letters, so no category,
decomposition or mixed-script check fired and reasoning handling
was lost silently (probed 2026-12-17, HOLES=2/21, then 0/21 twice).
Refused only in the exact family-digit position; the same letters
elsewhere in an honest name stay legal.
"""
import pytest

from core.model_policy import is_reasoning_model


@pytest.mark.parametrize("name", [
    "gpt-\u01bd", "gpt\u01bd", "gpt\u01bc",           # ƽ/Ƽ as 5
    "gpt-\u01bd-terra", "gpt-\u01bdterra", "gpt\u01bdterra",
    "openai/gpt-\u01bd-terra", "openai_gpt-\u01bd",  # provider forms
    "o\u01b7", "o\u0292", "o\u01b8", "o\u01b9",      # Ʒ/ʒ/Ƹ/ƹ as 3
    "o\u01b7-mini", "o\u01b7mini",
    "o\u0196", "o\u0131",                            # Ɩ/ı as 1
])
def test_digit_twin_family_refused(name):
    with pytest.raises(ValueError):
        is_reasoning_model(name)


@pytest.mark.parametrize("name,expected", [
    ("gpt-5", True),
    ("gpt-5.6-terra", True),
    ("o3-mini", True),
    ("o1", True),
    ("gpt-\u01bd5", False),      # digit after twin: gpt-55 analogue
    ("o\u01b74", False),         # o34 analogue, different family
    ("\u01b7enith-1", False),    # Ʒ outside family position stays legal
    ("model-\u01bd", False),     # ƽ outside family position stays legal
    ("\u043c\u043e\u0434\u0435\u043b\u044c-1", False),  # honest foreign
    ("command-r+", False),
    ("gpt-50", False),
])
def test_honest_names_unchanged(name, expected):
    assert is_reasoning_model(name) is expected
