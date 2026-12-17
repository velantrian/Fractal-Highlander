"""Memory doctor must not attest accented/Zs model names the runtime refuses.

Probed 2026-12-17: precomposed accented letters ("café-5", "gpt-ü",
"résumé-1") are NFKC-stable, so the doctor's NFKC check attested them
model_policy "ok", while model_policy._reject_dirty refuses every
non-ASCII char whose NFKD decomposition is ASCII plus combining marks
and llm._clean_model_name silently falls back to a different model.
A single-char scan (U+0020..U+2FFF, two templates, plus U+3000..
U+1FFFF) found 977 such insertions over 489 distinct chars: 488
accented Lu/Ll plus U+1680 OGHAM SPACE MARK, the one Zs glyph NFKC
leaves alone. The doctor now mirrors both runtime rules exactly.
"""
import pytest

from core.memory_doctor import _is_clean_model_name
from core.model_policy import is_reasoning_model

REFUSED = [
    "café-5", "gpt-é", "résumé-1", "naïve-model", "gpt-ü",
    "señor-5", "gpt-å", "À-model", "gpt-ç", "gpt-ÿ",
    "gpt-ā", "gpt-ē", "gpt-ő", "gpt-ű", "gpt-ș",
    "gpt\u16805", "gpt-\u1680",  # leading U+1680 is stripped as padding by runtime
]

# No ASCII NFKD decomposition: legal in the runtime, so the doctor
# must keep attesting them (the mirror must not over-refuse).
HONEST = [
    "gpt-5.6-terra", "gpt-ø", "gpt-ß", "gpt-æ", "gpt-œ",
    "gpt-ł", "gpt-đ", "gpt-ı", "модель-5", "text-embedding-3-small",
    "openai/gpt-5:free", "command-r+",
]


@pytest.mark.parametrize("name", REFUSED)
def test_accented_or_zs_names_not_attested(name):
    # Mirror guard: the runtime really does refuse these, so the
    # doctor attesting them "ok" would hide a silent model fallback.
    with pytest.raises(ValueError):
        is_reasoning_model(name)
    assert not _is_clean_model_name(name)


@pytest.mark.parametrize("name", HONEST)
def test_honest_names_stay_legal(name):
    is_reasoning_model(name)  # runtime accepts; doctor must agree
    assert _is_clean_model_name(name)
