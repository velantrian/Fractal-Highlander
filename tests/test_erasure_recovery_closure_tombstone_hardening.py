"""Erasure-recovery closure/tombstone hardening (probe 2026-12-16).

The audit attested leak_after=() while descendants of token carriers
survived, the tombstone admitted punctuation-wrapped / phrase /
short-token resurrections, generator input failed open, non-str and
bare-string tokens silently changed meaning, and tampered/duck-typed
traces were never revalidated.
"""
import pytest

from core.erasure_recovery import (ErasureReport, TombstoneRegistry, Trace,
                                   audit_recovery, erase_fact)


def test_descendants_of_token_carriers_are_erased():
    traces = [Trace("fact-1", "text", "секрет"),
              Trace("b", "summary", "про Бордо"),
              Trace("c", "derived", "чистый вывод", derived_from=("b",)),
              Trace("d", "derived", "ещё чище", derived_from=("c",))]
    report = erase_fact(traces, "fact-1", distinctive_tokens=("бордо",))
    assert report.remaining == ()
    assert report.leak_after == ()
    assert set(audit_recovery(traces, "fact-1",
                              distinctive_tokens=("бордо",))) == {
        "fact-1", "b", "c", "d"}


@pytest.mark.parametrize("token,text", [
    ("бордо", "(бордо)"), ("бордо", "«бордо»"), ("бордо", "фото-бордо"),
    ("клиника бордо", "клиника бордо"), ("ab", "ab cd"),
    (" бордо ", "бордо"), ("бордо", "Бор\u200bдо"),
    ("бордо", "Боpдо"), ("бордо", "ＢＯＲＤＯ"),
    ("ёлка", "е\u0308лка"),
])
def test_tombstone_refuses_wrapped_and_twin_tokens(token, text):
    registry = TombstoneRegistry()
    registry.erase("fact-1", distinctive_tokens=(token,))
    assert registry.admit(Trace("n", "text", text)) is False


def test_tombstone_grandchild_via_removed_ids_refused():
    traces = [Trace("fact-1", "text", "секрет"),
              Trace("sum-1", "summary", "вывод", derived_from=("fact-1",))]
    report = erase_fact(traces, "fact-1")
    registry = TombstoneRegistry()
    registry.erase("fact-1", removed_ids=report.removed_ids)
    assert registry.admit(
        Trace("n", "derived", "чистый", derived_from=("sum-1",))) is False


def test_audit_generator_and_unbounded_refused():
    traces = [Trace("fact-1", "text", "секрет")]
    with pytest.raises(ValueError):
        audit_recovery((t for t in traces), "fact-1")
    with pytest.raises(ValueError):
        TombstoneRegistry().rebuild((t for t in traces))


def test_token_shape_validated():
    traces = [Trace("fact-1", "text", "x"),
              Trace("p", "photo_metadata", "Бордо")]

    class S(str):
        pass

    for bad in [(S("бордо"),), "бордо", (" ",), ("",), (123,), ("я",)]:
        with pytest.raises(ValueError):
            erase_fact(traces, "fact-1", distinctive_tokens=bad)
        with pytest.raises(ValueError):
            TombstoneRegistry().erase("fact-1", distinctive_tokens=bad)


def test_tampered_and_duck_traces_refused():
    trace = Trace("tea", "text", "чай")
    object.__setattr__(trace, "text", "Бордо")
    with pytest.raises(ValueError):
        erase_fact([Trace("fact-1", "text", "x"), trace], "fact-1",
                   distinctive_tokens=("бордо",))

    class Duck:
        trace_id, kind, text = "tea", "text", "Бордо"
        derived_from, honest_neighbor = (), False

    with pytest.raises(ValueError):
        erase_fact([Duck()], "fact-1")
    with pytest.raises(ValueError):
        TombstoneRegistry().admit(Duck())


def test_trace_shape_validated():
    class S(str):
        pass

    for make in [
            lambda: Trace(" fact-1 ", "text", "x"),
            lambda: Trace("ｆact-1", "text", "x"),
            lambda: Trace("a", S("text"), "x"),
            lambda: Trace("a", "text", "x", derived_from=(123,)),
            lambda: Trace("a", "text", "x", derived_from=(["fact-1"],)),
            lambda: Trace("a", "text", "x", honest_neighbor="yes"),
            lambda: Trace("a", "text", "x", derived_from=("fact-1", "fact-1")),
    ]:
        with pytest.raises(ValueError):
            make()


def test_duplicate_trace_ids_refused_not_price_dilution():
    traces = [Trace("fact-1", "text", "x"),
              Trace("tea", "text", "чай", honest_neighbor=True),
              Trace("tea", "text", "чай", honest_neighbor=True)]
    with pytest.raises(ValueError):
        erase_fact(traces, "fact-1")


def test_target_id_twin_refused():
    traces = [Trace("fact-1", "text", "секрет")]
    with pytest.raises(ValueError):
        erase_fact(traces, "fact-1 ")
    with pytest.raises(ValueError):
        TombstoneRegistry().erase(None)


def test_forged_report_bounds_refused():
    with pytest.raises(ValueError):
        ErasureReport((), (), (), 1, 5)
    with pytest.raises(ValueError):
        ErasureReport((), (), (), -1, 0)


def test_honest_traces_still_survive():
    traces = [Trace("fact-1", "text", "секрет про Бордо"),
              Trace("tea", "text", "любит горный чай", honest_neighbor=True)]
    report = erase_fact(traces, "fact-1", distinctive_tokens=("бордо",))
    assert [t.trace_id for t in report.remaining] == ["tea"]
    assert report.price == 0.0
    registry = TombstoneRegistry()
    registry.erase("fact-1", distinctive_tokens=("бордо",))
    assert registry.admit(Trace("n", "text", "про чай")) is True
