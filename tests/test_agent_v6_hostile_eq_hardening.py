"""Hostile __eq__/__hash__/__bool__ at agent_v6 boundaries (2026-12-17).

Probe hidden_files/agent-v6-hostile-eq-probe-2026-12-17-1015.py:
8/13 holes on pre-fix, 0/13 after. Foreign objects must never be
consulted for truthiness/equality/hashing before exact-type checks,
a tampered gate seal must not re-bless a rewritten audience, and a
planted gate-cache entry must not attest a denied record.
"""
import pytest

from core.agent_v6 import (CorpusRecord, HostToolbox, render_packet_prompt,
                           _strict_args)
from core.contracts_v6 import SearchIndexInput
from core.verifier import Source

SECRET = "SECRET_MARKER_1015"


class BoolRaise:
    def __bool__(self):
        raise KeyboardInterrupt(SECRET)


class BoolFalse:
    def __bool__(self):
        return False


class EqRaise:
    """Any compare raises once armed.

    A dict literal compares equal-hash keys while it is built, and how often
    depends on the per-process string hash: counting "the first compare is
    the insertion" aborted the whole run for about one hash seed in eight.
    """
    def __init__(self, armed=True):
        self.armed = armed

    def __hash__(self):
        return hash("query")

    def __eq__(self, other):
        if self.armed:
            raise KeyboardInterrupt(SECRET)
        return False


class EqTrue:
    def __hash__(self):
        return 0

    def __eq__(self, other):
        return True


def rec(allowed=()):
    return CorpusRecord(Source("DOC-1", "Бюджет пилота один доллар."),
                        "DOC-1", allowed_recipients=allowed)


@pytest.mark.parametrize("facts", [BoolRaise(), BoolFalse(), "x", 1, None])
def test_render_facts_foreign_rejected_without_bool(facts):
    with pytest.raises(ValueError) as exc:
        render_packet_prompt({}, None, facts)
    assert SECRET not in str(exc.value)


def test_render_facts_plain_empty_ok():
    assert "Highlander" in render_packet_prompt({"tools": []}, None, [])
    assert "Highlander" in render_packet_prompt({"tools": []})


def test_strict_args_hostile_key_no_eq_consulted():
    hostile = EqRaise(armed=False)
    args = {hostile: 1, "query": "x"}
    hostile.armed = True
    with pytest.raises(ValueError) as exc:
        _strict_args(args, {"query": ("str", ...)})
    assert SECRET not in str(exc.value)


def test_strict_args_plain_still_ok_and_unknown_rejected():
    assert _strict_args({"query": "x"}, {"query": ("str", ...)}) == {"query": "x"}
    with pytest.raises(ValueError):
        _strict_args({"nope": 1}, {"query": ("str", ...)})


def test_seal_always_true_does_not_rebless_tampered_audience():
    r = rec()
    object.__setattr__(r, "allowed_recipients", ("mallory",))
    object.__setattr__(r, "_gate_seal", EqTrue())
    with pytest.raises(ValueError):
        r.__post_init__()


def test_seal_raising_eq_no_leak():
    r = rec()
    object.__setattr__(r, "_gate_seal", EqRaise())
    with pytest.raises(ValueError) as exc:
        r.__post_init__()
    assert SECRET not in str(exc.value)


def test_seal_intact_record_revalidates():
    r = rec(allowed=("wife",))
    r.__post_init__()  # honest seal: no raise
    assert r.allowed_recipients == ("wife",)


def test_swapped_ledger_hostile_bool_rejected():
    tb = HostToolbox([rec()])
    tb.ledger = BoolRaise()
    with pytest.raises(ValueError) as exc:
        tb.search_index(SearchIndexInput("бюджет"))
    assert SECRET not in str(exc.value)


@pytest.mark.parametrize("planted", [True, BoolRaise(), ("x", True), 1])
def test_planted_gate_cache_never_attests_denied(planted):
    tb = HostToolbox([rec(allowed=("wife",))], requester_id="mallory")
    tb._gate_cache[(("wife",), ())] = planted
    assert tb.search_index(SearchIndexInput("бюджет")).hits == ()


def test_gate_cache_swapped_type_fails_closed():
    tb = HostToolbox([rec()])
    tb._gate_cache = {}
    assert tb.search_index(SearchIndexInput("бюджет")).hits == ()


def test_gate_allowed_record_still_visible_and_cached():
    tb = HostToolbox([rec(allowed=("wife",))], requester_id="wife")
    assert len(tb.search_index(SearchIndexInput("бюджет")).hits) == 1
    assert len(tb.search_index(SearchIndexInput("бюджет")).hits) == 1
