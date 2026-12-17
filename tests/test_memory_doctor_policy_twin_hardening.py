"""Memory doctor must not attest model names the runtime policy refuses.

Probed 2026-12-16: non-ASCII decimal-digit twins ("gpt-٥"), pipe
look-alikes ("gpt¦5"), white bullet / modifier glyphs, dangling
joiners/separators ("-gpt-5", "gpt-5/") and empty segments
("openai//gpt-5", "gpt-5..terra") all attested model_policy "ok"
although model_policy.is_reasoning_model refuses them loudly and
llm._clean_model_name silently falls back to a different model.
"""
import pytest

from core.memory_doctor import _is_clean_model_name

REFUSED = [
    "gpt-٥", "gpt-५",            # non-ASCII decimal digit twins
    "gpt¦5", "gpt❘5",            # pipe look-alikes
    "gpt◦5", "gptˆ5",            # white bullet / modifier glyph
    "-gpt-5", "gpt-5-", "_gpt-5", "gpt-5_",
    "/gpt-5", "gpt-5/", "openai//gpt-5", "gpt-5..terra",
    ".gpt-5", "gpt-5.", "@gpt-5", "gpt-5@", "gpt-5:", "::gpt-5",
    "openai\\", "\\gpt-5", "gpt-5|", "|gpt-5",
]

HONEST = [
    "gpt-5.6-terra", "gpt-5.6-luna", "openai/gpt-5:free", "command-r+",
    "~anthropic/claude", "gpt-ø", "модель", "text-embedding-3-small",
    "o1", "gpt--5", "gpt__5", "openai\\gpt-5", "openai|gpt-5",
    "openai@gpt-5", "openai.gpt-5", "gpt_5", "o3_mini",
]


@pytest.mark.parametrize("name", REFUSED)
def test_policy_refused_model_names_not_attested(name):
    assert not _is_clean_model_name(name)


@pytest.mark.parametrize("name", HONEST)
def test_honest_model_names_stay_legal(name):
    assert _is_clean_model_name(name)
