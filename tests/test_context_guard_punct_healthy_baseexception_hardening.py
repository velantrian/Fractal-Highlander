"""Context-guard punctuation-healthy / fail-soft hardening (2026-12-17).

Red probe (hidden_files/context-guard-punct-baseexception-probe-
2026-12-17-0345.py) HOLES=20/22: "OK."/"(OK)"/"_OK_"/"O.K."/
"OK<ZWSP>" attested as-is over a real failed scope and on an empty
degraded context; a mutated non-iterable source_ids crashed the
fail-soft receipt; 8192 dirty source-count keys hid the real counts
silently; a context property raising a BaseException subclass
escaped the fail-soft path. Honest statuses (NOT-OK, OKAY, OK2,
DEGRADED_PARTIAL) must stay untouched.
"""
import pytest

from core.context_guard import build_context_receipt, degraded_context
from core.types import ContextResult


def _ctx(failed=True):
    ctx = ContextResult(text="hi", token_estimate=1,
                        sources={"episodes": 1}, source_ids=["ep-1"])
    if failed:
        object.__setattr__(ctx, "failed_scopes", ["personal"])
    return ctx


@pytest.mark.parametrize("status", [
    "OK.", "OK!", "(OK)", "SUCCESS.", "HEALTHY!", "OK:", "OK-",
    "_OK_", "O.K.", "OK\u200b", "O\u200dK", "SUCCESS\ufe0f",
    "OK\U00013441", "OK\u115f",
])
def test_punctuated_healthy_downgrades_over_failed_scope(status):
    receipt = build_context_receipt(query="q", context=_ctx(), status=status)
    assert receipt.status == "DEGRADED_PARTIAL"
    assert "failed scopes: personal" in receipt.reason


@pytest.mark.parametrize("status", ["OK.", "SUCCESS!", "(HEALTHY)"])
def test_punctuated_healthy_never_attests_empty_degraded(status):
    ctx = degraded_context(query="q", status=status, reason="x",
                           max_tokens=10)
    assert ctx.receipt.status == "DEGRADED_ERROR"


@pytest.mark.parametrize("status", [
    "NOT-OK", "OKAY", "OK2", "DEGRADED_PARTIAL", "FAILED",
])
def test_honest_non_healthy_statuses_untouched(status):
    receipt = build_context_receipt(query="q", context=_ctx(), status=status)
    assert receipt.status == status


def test_healthy_control_without_failure_stays_ok():
    receipt = build_context_receipt(query="q", context=_ctx(False),
                                    status="OK")
    assert receipt.status == "OK"
    assert receipt.source_ids == ["ep-1"]


@pytest.mark.parametrize("bad", [123, 4.5, object()])
def test_mutated_non_iterable_source_ids_drop_not_crash(bad):
    ctx = _ctx(False)
    object.__setattr__(ctx, "source_ids", bad)
    assert build_context_receipt(query="q", context=ctx).source_ids == []


def test_explicit_non_iterable_source_ids_drop_not_crash():
    receipt = build_context_receipt(query="q", context=_ctx(False),
                                    source_ids=123)
    assert receipt.source_ids == []


def test_raising_source_ids_iterator_drops_not_crash():
    def boom():
        yield "ep-1"
        raise RuntimeError("boom")

    receipt = build_context_receipt(query="q", context=_ctx(False),
                                    source_ids=boom())
    assert receipt.source_ids == []


def test_str_source_ids_still_refused():
    with pytest.raises(TypeError):
        build_context_receipt(query="q", context=_ctx(False),
                              source_ids="ep-1")


def test_counts_behind_scan_cap_named_not_silent():
    ctx = _ctx(False)
    big = {f"bad key {i}": 1 for i in range(8192)}
    big["episodes"] = 7
    object.__setattr__(ctx, "sources", big)
    receipt = build_context_receipt(query="q", context=ctx)
    assert "source counts scan truncated" in receipt.reason


class _Boom(BaseException):
    pass


class _EvilText:
    @property
    def text(self):
        raise _Boom("x")

    source_ids = ["ep-1"]
    failed_scopes = []
    sources = {"episodes": 1}
    token_estimate = 1


class _EvilFailedScopes:
    text = "hi"
    source_ids = ["ep-1"]
    sources = {"episodes": 1}
    token_estimate = 1

    @property
    def failed_scopes(self):
        raise _Boom("x")


def test_baseexception_text_property_does_not_crash_receipt():
    receipt = build_context_receipt(query="q", context=_EvilText())
    assert receipt.status == "OK"
    assert "x" not in receipt.reason


def test_unreadable_failed_scopes_degrade_as_unknown():
    receipt = build_context_receipt(query="q", context=_EvilFailedScopes(),
                                    status="OK")
    assert receipt.status == "DEGRADED_PARTIAL"
    assert "failed scopes: unknown" in receipt.reason
