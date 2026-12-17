"""agent_v6 stems must see scripts whose vowel signs are Mn/Mc marks.

The continuation class was a hand-listed range set: Bengali, Tamil,
Telugu, Kannada, Gujarati, Punjabi, Oriya, Sinhala, Myanmar, Khmer
and Tibetan stemmed to nothing and Hindi भाषा vanished (probe
2026-12-16) — search blind in those scripts, and an unverified
Bengali clause padded onto a CONFIRMED answer was invisible to the
coverage check.  The class is now built from the distinct Mn/Mc
marks actually present, cached per alphabet.
"""

from __future__ import annotations

from core.agent_v6 import CorpusRecord, HostToolbox, _stems
from core.contracts_v6 import AtomicClaim, SearchIndexInput, SubmitVerdictInput
from core.observer import EssenceState, IndexEntry, ObserverPlanner, _tokens
from core.verifier import Source


def test_indic_and_se_asian_scripts_visible():
    assert _stems("हिन्दी भाषा सुन्दर") == {"हिन्दी", "भाषा", "सुन्दर"}
    assert _stems("বাংলা ভাষা সুন্দর") == {"বাংলা", "ভাষা", "সুন্দর"}
    assert _stems("தமிழ் மொழி அழகு") == {"தமிழ்", "மொழி", "அழகு"}
    assert _stems("తెలుగు భాష") == {"తెలుగు", "భాష"}
    assert _stems("ಕನ್ನಡ ಭಾಷೆ") == {"ಕನ್ನಡ", "ಭಾಷೆ"}
    assert _stems("മലയാളം ഭാഷ") == {"മലയാളം", "ഭാഷ"}
    assert _stems("ગુજરાતી ભાષા") == {"ગુજરાત", "ભાષા"}  # 6-char stem cap
    assert _stems("ਪੰਜਾਬੀ ਭਾਸ਼ਾ") == {"ਪੰਜਾਬੀ", "ਭਾਸ਼ਾ"}
    assert _stems("ଓଡ଼ିଆ ଭାଷା") == {"ଓଡ଼ିଆ", "ଭାଷା"}
    assert _stems("සිංහල භාෂාව") == {"සිංහල", "භාෂාව"}
    assert _stems("မြန်မာ ဘာသာ") == {"မြန်မာ", "ဘာသာ"}
    assert _stems("ភាសាខ្មែរ ស្អាត") == {"ភាសាខ្", "ស្អាត"}
    assert _stems("བོད་སྐད་ཡིག") == {"བོད", "སྐད", "ཡིག"}  # tsheg separates


def test_vowel_signs_distinguish_not_folded():
    assert _stems("भाषा") != _stems("भषा")
    assert _stems("কিনা") != _stems("কানা")
    # A leading mark starts no token; it cannot mint a stem alone.
    assert _stems("\u093e\u093f") == set()


def test_legacy_scripts_unchanged():
    assert _stems("бюджет города 2026") == {"бюджет", "города", "2026"}
    assert _stems("café résumé") == {"café", "résumé"}
    assert _stems("กินข้าว") == {"กินข้า"}
    assert _stems("б\u0301ез") == {"без"}  # stray Mn still joins
    assert {"猫", "好き"} <= _stems("猫が好きです")


def _tb(text):
    return HostToolbox([CorpusRecord(Source("DOC", text), "DOC")])


def test_search_finds_bengali_and_hindi_records():
    tb = _tb("বাংলা ভাষা সুন্দর। हिन्दी भाषा।")
    assert tb.search_index(SearchIndexInput("বাংলা")).hits
    assert tb.search_index(SearchIndexInput("भाषा")).hits
    assert tb.search_index(SearchIndexInput("தமிழ்")).hits == ()


def test_observer_tokens_and_plan_see_mark_scripts():
    # Same root bug in core.observer._tokens ([^\W_]+ only): Hindi
    # stemmed to nothing, Bengali to a fragment.
    assert _tokens("हिन्दी भाषा") == {"हिन्दी", "भाषा"}
    assert _tokens("বাংলা ভাষা") == {"বাংলা", "ভাষা"}
    assert _tokens("กินข้าว") == {"กินข้าว"}
    assert _tokens("бюджет города") == {"бюджет", "города"}
    state = EssenceState(
        owner="velan", scope="test", gist="বাংলা", goal="বাংলা",
        index=(IndexEntry("e1", "memory", "বাংলা", ("বাংলা",), "doc1"),))
    plan = ObserverPlanner().plan("বাংলা?", state, budget_chars=200)
    assert plan.status == "planned"
    assert plan.selected_ids == ("e1",)


def test_confirmed_refused_with_unverified_bengali_padding():
    text = "Бюджет города утверждён советом."
    tb = _tb(text)
    sid = tb.search_index(SearchIndexInput("бюджет")).hits[0].src_id
    claim = AtomicClaim(text, "SOURCE", (f"{sid}:S1",))
    out = tb.submit_verdict(SubmitVerdictInput(
        "CONFIRMED", text + " বাংলা ভাষা সুন্দর", (claim,)))
    assert not out.accepted
    honest = tb.submit_verdict(SubmitVerdictInput("CONFIRMED", text, (claim,)))
    assert honest.accepted
