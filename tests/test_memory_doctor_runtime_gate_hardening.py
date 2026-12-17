"""Doctor must not attest "ok" a model name the runtime refuses.

The manual twin mirrors in _is_clean_model_name drifted when
model_policy learned the small-capital/IPA twins: "ɢᴘᴛ-5" attested
clean in the doctor while _reject_dirty refused it and the env name
silently fell back to a different model (probed 2026-12-17,
differential fuzz 104/3026 doctor-only). The o/digit family twins
("ο3", "gpt-ƽ") are refused only by is_reasoning_model. The doctor
now asks the runtime itself as the final gate, like
llm._clean_model_name; its stricter padding/colon checks stay.
"""
import pytest

from core.memory_doctor import _is_clean_model_name
from core.model_policy import is_reasoning_model


@pytest.mark.parametrize("name", [
    "\u0262\u1d18\u1d1b-5",   # ɢᴘᴛ-5 small-capital twin
    "\u1d00\u1d04\u1d07",     # ᴀᴄᴇ
    "\u0299\u1d07\u0280\u1d1b",  # ʙᴇʀᴛ
    "gpt-\u1d00",             # gpt-ᴀ
    "\u03bf3",                # ο3 Greek o-twin
    "\u00f83",                # ø3
    "gpt-\u01bd",             # gpt-ƽ tone-five digit twin
    "o\u0292",                # oʒ ezh digit twin
])
def test_doctor_refuses_runtime_refused_twins(name):
    with pytest.raises((TypeError, ValueError)):
        is_reasoning_model(name)
    assert _is_clean_model_name(name) is False


@pytest.mark.parametrize("name", [
    "gpt-5.6-terra", "command-r+", "~gpt-5", "openai/gpt-5",
    "модель-1", "α3", "gpt-ø", "gpt-ß", "text-embedding-3-small",
])
def test_doctor_keeps_honest_names_clean(name):
    is_reasoning_model(name)  # runtime accepts
    assert _is_clean_model_name(name) is True


@pytest.mark.parametrize("name", [" gpt-5", "gpt-5 ", "gpt\u22365"])
def test_doctor_stays_stricter_than_runtime_on_padding_and_colon_twin(name):
    # Runtime strips honest padding / accepts the colon look-alike
    # segment; a stored padded or twin name is still broken policy
    # for the doctor's attestation.
    assert _is_clean_model_name(name) is False
