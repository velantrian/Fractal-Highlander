"""Verifier invisible/forged hardening: forged eligibility, invisible
negation/number twins, NaN thresholds/NLI, duplicate source identity."""
import math

import pytest

from core.verifier import (
    HighlanderVerifier, NLIResult, Source, extract_critical, normalize_text,
    parse_utc, split_sentences,
)

TEXT = "Проект не отменён, бюджет 50 евро."


class EvilStr(str):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash("verified")


def src(**kw):
    base = dict(source_id="SRC-1", text=TEXT)
    base.update(kw)
    return Source(**base)


_DEFAULT = object()


def verify(answer=TEXT, quote=TEXT, sources=_DEFAULT, v=None):
    return (v or HighlanderVerifier()).verify_quote_answer(
        answer, quote, [src()] if sources is _DEFAULT else sources)


def test_honest_still_confirmed():
    assert verify().status == "CONFIRMED"


@pytest.mark.parametrize("field,value", [
    ("status", EvilStr("tainted")),
    ("owner_scope", EvilStr("guest")),
    ("evidence_tier", EvilStr("secondary")),
    ("source_id", EvilStr("SRC-1")),
    ("text", EvilStr(TEXT)),
])
def test_forged_str_fields_not_eligible(field, value):
    s = src(**{field: value})
    assert not HighlanderVerifier().is_eligible(s)
    assert verify(sources=[s]).status == "UNKNOWN"


@pytest.mark.parametrize("kw", [
    {"tainted": 0}, {"tainted": ""}, {"primary": 1},
    {"source_id": "SRC-1\u2800"}, {"source_id": "\u2800"},
    {"source_id": "///"}, {"source_id": " SRC-1"},
    {"text": TEXT + "\u200b"}, {"text": "\u2800\u2800"},
    {"conflict_key": "k\u2800"}, {"supersedes": "A\u200b"},
    {"date": "2026-01-01T00:00:00Z\u200b"},
])
def test_invisible_or_lying_source_not_eligible(kw):
    assert not HighlanderVerifier().is_eligible(src(**kw))


def test_source_subclass_not_eligible():
    class Sub(Source):
        pass
    assert not HighlanderVerifier().is_eligible(Sub(source_id="S", text=TEXT))


@pytest.mark.parametrize("bad", [
    "Проект н\u200bе отменён, бюджет 50 евро.",
    "Проект не\u2800отменён, бюджет 50 евро.",
    "Проект не отменён, бюджет 5\u200b0 евро.",
    "Проект не отменён, бюджет 50 евро.\ue000",
])
def test_invisible_answer_or_quote_rejected(bad):
    assert verify(answer=bad).reason == "ERR_INVISIBLE_INPUT"
    assert verify(quote=bad).reason == "ERR_INVISIBLE_INPUT"


@pytest.mark.parametrize("kw", [
    {"nli_entailment_threshold": float("nan")},
    {"nli_contradiction_threshold": float("inf")},
    {"min_lexical_overlap": -0.1},
    {"min_lexical_overlap": 1.1},
    {"min_lexical_overlap": True},
    {"owner_scope": EvilStr("velan:highlander_dev")},
    {"owner_scope": "scope\u2800"},
    {"nli_checker": "not-callable"},
])
def test_invalid_verifier_config_rejected(kw):
    with pytest.raises(ValueError):
        HighlanderVerifier(**kw)


@pytest.mark.parametrize("result", [
    NLIResult("entailment", float("nan")),
    NLIResult("entailment", float("inf")),
    NLIResult("entailment", 1.5),
    NLIResult(EvilStr("entailment"), 1.0),
    NLIResult("maybe", 1.0),
    ("entailment", 1.0),
    None,
])
def test_invalid_nli_result_fail_closed(result):
    v = HighlanderVerifier(nli_checker=lambda a, b: result)
    assert verify(v=v).status == "UNKNOWN"


def test_nli_checker_exception_fail_closed():
    def boom(a, b):
        raise RuntimeError("down")
    assert verify(v=HighlanderVerifier(nli_checker=boom)).reason == "ERR_NLI_CHECKER_FAILED"


def test_duplicate_source_id_rejected():
    assert verify(sources=[src(), src()]).reason == "ERR_DUPLICATE_SOURCE_ID"


def test_duplicate_id_cannot_win_conflict():
    a = src(source_id="A", text="Один текст.", conflict_key="k",
            date="2026-01-01T00:00:00Z")
    b = src(source_id="A", text="Другой текст.", conflict_key="k",
            date="2026-01-02T00:00:00Z", supersedes="A")
    assert HighlanderVerifier().resolve_conflicts([a, b]) == {}


def test_invisible_conflict_key_excluded_not_twin_group():
    a = src(source_id="A", text="Текст один.", conflict_key="k\u2800")
    b = src(source_id="B", text="Текст два.", conflict_key="k")
    out = HighlanderVerifier().resolve_conflicts([a, b])
    assert list(out) == ["k"]


@pytest.mark.parametrize("sources", [None, "SRC-1", {1: 2}, iter([src()])])
def test_non_sequence_sources_rejected(sources):
    assert verify(sources=sources).status == "UNKNOWN"
    assert HighlanderVerifier().resolve_conflicts(sources) == {}


def test_oversized_inputs_rejected():
    assert verify(answer="а" * 200_001).reason == "ERR_INPUT_TOO_LARGE"
    assert verify(sources=[src()] * 1001).reason == "ERR_INVALID_SOURCES"


def test_helpers_fail_closed_on_invisible():
    assert normalize_text("не\u200bотменён") == ""
    assert split_sentences("Текст.\u2800") == []
    assert parse_utc(EvilStr("2026-01-01T00:00:00Z")) is None
    assert extract_critical("бюджет 5\u200b0 евро").numbers == frozenset()
    assert not math.isnan(HighlanderVerifier().min_lexical_overlap)
