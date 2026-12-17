"""Memory doctor must not attest affix empty-segment model names.

Probed 2026-12-16: model_policy strips one leading/trailing "+"/"~"
provider affix and reads interior "+"/"~" as segment separators, so
"++gpt-5", "gpt-5+~", "gpt++terra", "+/gpt-5" and "gpt+/terra" all
refuse in is_reasoning_model and llm._clean_model_name silently falls
back to a different model — yet the doctor attested all 37 probed
forms model_policy "ok". The doctor now mirrors that segment logic.
"""
import pytest

from core.memory_doctor import _is_clean_model_name
from core.model_policy import is_reasoning_model

REFUSED = [
    "++gpt-5", "~~gpt-5", "+~gpt-5", "~+gpt-5",
    "gpt-5++", "gpt-5~~", "gpt-5+~", "gpt-5~+",
    "gpt++terra", "gpt~~terra", "gpt+~terra", "gpt~+terra",
    "+/gpt-5", "~/gpt-5", "gpt-5/+", "gpt-5/~",
    "gpt/+terra", "gpt/~terra", "gpt+/terra", "gpt~/terra",
    "+:gpt-5", "gpt-5:+", "gpt:+terra", "gpt+:terra",
    "+.gpt-5", "gpt-5.+", "gpt.+terra", "gpt+.terra",
    "+@gpt-5", "gpt@+terra", "gpt+@terra",
    "+|gpt-5", "gpt|+terra", "gpt+|terra",
    "+\\gpt-5", "gpt\\+terra", "gpt+\\terra",
]

HONEST = [
    "gpt-5", "openai/gpt-5", "gpt-5:free", "command-r+",
    "~anthropic/claude", "+gpt-5", "gpt-5+", "~gpt-5",
    "gpt+terra", "gpt~terra", "модель", "text-embedding-3-small",
    "gpt--5", "gpt__5", "gpt-+terra", "gpt_+terra",
]


@pytest.mark.parametrize("name", REFUSED)
def test_affix_empty_segment_names_not_attested(name):
    # Mirror guard: the runtime really does refuse these, so the
    # doctor attesting them "ok" would hide a silent model fallback.
    with pytest.raises(ValueError):
        is_reasoning_model(name)
    assert not _is_clean_model_name(name)


@pytest.mark.parametrize("name", HONEST)
def test_honest_affix_names_stay_legal(name):
    is_reasoning_model(name)  # runtime accepts; doctor must agree
    assert _is_clean_model_name(name)
