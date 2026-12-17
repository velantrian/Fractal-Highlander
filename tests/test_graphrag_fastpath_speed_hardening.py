"""Fast-path speed hardening for core/graphrag_policy (2026-12-17).

Two exact-equivalence shortcuts on the fast-answer routing path:
safe-alphabet queries skip the per-character category audit in
_normalize_query, and quote-free queries take word_tokens (findall)
instead of word_token_spans (a tuple per token). Semantics pinned:
quoted/negated/mentioned/restricted cues and exotic-glyph twins must
route exactly as before (differential probe vs the pre-fix module:
5,199 cases, 0 diffs, twice).
"""
import unicodedata

import core.graphrag_policy as g
from core.graphrag_policy import RetrievalMode, plan_retrieval


def _mode(query):
    return plan_retrieval(query).effective_mode


# --- routing semantics unchanged -------------------------------------

def test_plain_cues_still_route():
    assert _mode("покажи общие темы") is RetrievalMode.GLOBAL
    assert _mode("overall themes please") is RetrievalMode.GLOBAL
    assert _mode("почему это связано") is RetrievalMode.DRIFT
    assert _mode("что ты помнишь про Гамбург") is RetrievalMode.LOCAL
    assert _mode("allgemeine Themen zeigen") is RetrievalMode.GLOBAL
    assert _mode("warum besteht ein Zusammenhang") is RetrievalMode.DRIFT


def test_negation_mention_restriction_unchanged():
    assert _mode("не нужно общих тем") is RetrievalMode.LOCAL
    assert _mode("общие темы не нужны") is RetrievalMode.LOCAL
    assert _mode("не знаю, покажи общие темы") is RetrievalMode.GLOBAL
    assert _mode("запись со словом почему") is RetrievalMode.LOCAL
    assert _mode("overall, but only this note") is RetrievalMode.LOCAL
    assert _mode("don't give overall themes") is RetrievalMode.LOCAL


def test_quoted_cue_suppressed_unpaired_quote_not():
    assert _mode("он написал «общие темы» — найди запись") \
        is RetrievalMode.LOCAL
    assert _mode('"overall themes" find the note') is RetrievalMode.LOCAL
    # Unpaired quote suppresses nothing: honest cue still routes.
    assert _mode("«общие темы покажи") is RetrievalMode.GLOBAL
    assert _mode("покажи общие темы»") is RetrievalMode.GLOBAL


def test_exotic_twins_take_slow_path_and_still_route():
    # Invisible glyph splitting a cue word: dropped, cue routes.
    assert _mode("th\u2800emes") is RetrievalMode.GLOBAL
    assert _mode("th\U00013441emes") is RetrievalMode.GLOBAL
    assert _mode("th\ufe0femes") is RetrievalMode.GLOBAL
    # Cf is a separator, not glue: both drift cues survive.
    assert _mode("why\u200dconnect") is RetrievalMode.DRIFT
    # Stressed negator/marker folds back to the honest word.
    assert _mode("ni\u0301cht globale Themen") is RetrievalMode.LOCAL
    assert _mode("запись со сло\u0301вом почему") is RetrievalMode.LOCAL
    # Fullwidth folds via NFKC before the safe-alphabet check.
    assert _mode("ｔｈｅｍｅｓ") is RetrievalMode.GLOBAL


def test_normalize_whitespace_forms():
    assert g._normalize_query("  общие   темы  ") == "общие темы"
    assert g._normalize_query("\tпочему\nсвязи\t") == "почему связи"
    assert g._normalize_query("общие\u00a0темы") == "общие темы"
    assert g._normalize_query("") == ""
    assert g._normalize_query("   ") == ""


# --- fast path actually taken / slow path preserved ------------------

def test_safe_query_skips_category_audit(monkeypatch):
    calls = []
    real = unicodedata.category

    def counting(ch):
        calls.append(ch)
        return real(ch)

    monkeypatch.setattr(g.unicodedata, "category", counting)
    text = "не нужно граф только факты не связи " * 200
    assert g._normalize_query(text.strip()) == text.strip()
    assert calls == []


def test_exotic_query_still_audited(monkeypatch):
    calls = []
    real = unicodedata.category

    def counting(ch):
        calls.append(ch)
        return real(ch)

    monkeypatch.setattr(g.unicodedata, "category", counting)
    assert g._normalize_query("th\u2800emes") == "themes"
    assert calls  # full audit ran for the exotic glyph


def test_quote_free_query_uses_tokens_not_spans(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("spans built for a quote-free query")

    monkeypatch.setattr(g, "word_token_spans", forbidden)
    assert _mode("покажи общие темы") is RetrievalMode.GLOBAL
    assert _mode("«общие темы покажи") is RetrievalMode.GLOBAL


def test_quoted_query_still_uses_spans(monkeypatch):
    seen = []
    real = g.word_token_spans

    def counting(*args, **kwargs):
        seen.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(g, "word_token_spans", counting)
    assert _mode("он написал «общие темы» — найди запись") \
        is RetrievalMode.LOCAL
    assert seen == [1]


def test_safe_alphabet_has_no_droppable_char():
    safe = [chr(c) for c in range(0x20, 0x7F)] + list(
        "абвгдежзийклмнопрстуфхцчшщъыьэюяёäöüß«»—–…")
    for ch in safe:
        assert ch not in g._BLANK_GLYPHS
        assert ch not in g._MC_VIRAMAS
        assert ch not in g._FORMAT_MN
        assert unicodedata.category(ch) not in ("Co", "Cn", "Me", "Cf")
        assert not g._is_variation_selector(ch)
        assert not ch.isspace() or ch == " "
