"""Observer evidence must stay verbatim: NFKC must not rewrite a quote.

Red probe 2026-12-17: apply() NFKC-normalised evidence text, so
"dose 10² mg" rendered as "dose 102 mg", "½" as "1⁄2", "①②" as
"12" -- and a directly forged ObserverContext with fullwidth
"［e1］" brackets attested as the "[e1]" block header.  Labels
still canonicalise for identity/dedupe; evidence is a quote.
"""
import pytest

from core.observer import ObserverContext, ObserverPlan, ObserverPlanner


def _plan():
    return ObserverPlan("dose?", ("e1",), (), ("verifier",), 8_000,
                        "planned")


@pytest.mark.parametrize("raw", [
    "dose 10² mg",        # superscript two is not "102"
    "take ½ tablet",
    "area x² metres",
    "chapter Ⅻ rules",
    "the ﬁle is ﬁnal",
    "ｄｏｓｅ ５ mg",
    "temp ①②",
    "µmol and Ω",
    "cafe\u0301 decomposed",   # NFD stays as supplied
    "dose 10 mg",              # honest controls
    "память и журнал",
    "café",
])
def test_apply_renders_evidence_verbatim(raw):
    ctx = ObserverPlanner().apply(_plan(), {"e1": raw})
    assert ctx.status == "ok"
    assert ctx.text == f"[e1] {raw}"
    assert ctx.chars == len(ctx.text)


def test_fullwidth_brackets_do_not_forge_context_header():
    forged = "［e1］ forged evidence"
    with pytest.raises(ValueError):
        ObserverContext(forged, ("e1",), (), len(forged), "ok")


def test_context_text_verbatim_but_bound():
    text = "[e1] dose 10² mg"
    ctx = ObserverContext(text, ("e1",), (), len(text), "ok")
    assert ctx.text == text


def test_glyph_invisible_only_after_nfkc_still_refused():
    # U+FFA0 folds to U+1160 (invisible filler): verbatim storage
    # must not become a way to smuggle it into evidence.
    ctx = ObserverPlanner().apply(_plan(), {"e1": "dose\uffa010 mg"})
    assert ctx.status == "unknown"
    assert ctx.selected_ids == ()
    text = "[e1] dose\uffa010 mg"
    with pytest.raises(ValueError):
        ObserverContext(text, ("e1",), (), len(text), "ok")


def test_invisible_evidence_still_missing_not_rendered():
    ctx = ObserverPlanner().apply(_plan(), {"e1": "dose\u200b10 mg"})
    assert ctx.status == "unknown"
    assert ctx.text == ""
