"""Probe wave 2026-12-16 ~09:00 CET (two read-only agents).

Confirmed before the fix, after rechecking the latest
closed classes (953 passed) and wave18 (399 passed):

1. U+1B44 BALINESE ADEG ADEG was the one Mc virama missing
   from every copied set and the central text_utils
   registry: "velan"+U+1B44 minted a parallel owner /
   person / place in identity/instance/observer/
   authorship and rendered raw in prompt payloads, while
   listed U+A9C0 was refused. Added to the central
   registry (Balinese block) and all 55 copied sets.
2. prompt_boundary attested C0-control-only text as a
   visible request/transcript/memory (_has_visible had
   no Cc check; _ESCAPED_RE covers only DEL/C1).
3. Double-space twins: identity person_name and observer
   labels/positions/questions never folded whitespace
   runs, so "Велан  Velan" was a parallel person, one
   position attested a two-position contradiction, and
   a duplicate place was selected twice. Labels fold;
   evidence text stays verbatim.
4. late_writes/read_receipts (and chat_persistence /
   erasure_scope) trusted a list/tuple subclass __iter__
   for driver records: an empty stored container invented
   a settlement/receipt row. Stored containers are now
   read via the base class.
5. memory_lifecycle.plan_consolidation trusted a
   container subclass __iter__ (invented PROMOTE
   candidate) and dict.get with an EqStr forged-hash/eq
   key (invented origin_class="owner"). Stored container
   + exact plain-str key scan, as dedupe_review._field.
6. rate_limit_retry hint regex required single spaces:
   "try  again in 3600s" was unreadable and the retry
   hammered the stated limit early.
"""
import asyncio
import os
from types import SimpleNamespace as NS

import pytest
from graphiti_core.llm_client.errors import RateLimitError

from core import authorship, identity, instance
from core import late_writes as lw
from core import memory_lifecycle as ml
from core import read_receipts as rr
from core.observer import (
    Contradiction, EssenceState, IndexEntry, ObserverPlanner)
from core.prompt_boundary import (
    build_memory_user_content, build_summary_user_content,
    serialize_prompt_payload)
from core.rate_limit_retry import _provider_hint_seconds
from core.text_utils import is_mixed_script_identifier

VIRAMA = "\u1b44"


def test_balinese_virama_refused_everywhere(monkeypatch):
    with pytest.raises(ValueError):
        authorship._clean_id(f"owner{VIRAMA}", "user_id")
    with pytest.raises(ValueError):
        identity._clean_label(f"velan{VIRAMA}", "user_id")
    with pytest.raises(ValueError):
        identity._clean_label(f"Велан{VIRAMA}", "person_name")
    monkeypatch.setenv("FRACTAL_USER_ID", f"velan{VIRAMA}")
    with pytest.raises(RuntimeError):
        instance.get_instance_user_id()
    with pytest.raises(ValueError):
        IndexEntry(f"place{VIRAMA}", "claim", "Alpha")
    with pytest.raises(ValueError):
        EssenceState(owner="velan", scope="s",
                     gist=f"alpha{VIRAMA}", goal="g")
    assert is_mixed_script_identifier(f"velan{VIRAMA}")
    assert "\\u1b44" in serialize_prompt_payload(
        {"x": f"velan{VIRAMA}"})
    # Honest Balinese text (native base) stays distinct/legal
    # in free-text normalization; plain ids still work.
    assert identity._clean_label("velan", "user_id") == "velan"
    assert identity._clean_label("Велан", "person_name") == "Велан"


@pytest.mark.parametrize("ctrl", ["\x00", "\x01", "\x08", "\x0e", "\x1f"])
def test_c0_control_only_is_not_visible(ctrl):
    with pytest.raises(ValueError):
        build_memory_user_content(ctrl)
    with pytest.raises(ValueError):
        build_summary_user_content(ctrl)
    out = build_memory_user_content("hi", ctrl)
    assert '"memory_context":' not in out
    assert '"current_user_request":"hi"' in out


def test_double_space_twins_collapse():
    assert identity._clean_label(
        "Велан  Velan", "person_name") == "Велан Velan"
    with pytest.raises(ValueError):
        Contradiction("topic", ("yes  always", "yes always"))
    state = EssenceState(
        owner="velan", scope="s", gist="g", goal="g",
        open_questions=("what  now?", "what now?"))
    assert state.open_questions == ("what now?",)
    idx = (IndexEntry("a", "claim", "Alpha  topic", ("alpha",)),
           IndexEntry("b", "claim", "Alpha topic", ("alpha",)))
    state = EssenceState(owner="velan", scope="s", gist="g",
                         goal="g", index=idx)
    assert ObserverPlanner().plan("alpha", state).selected_ids \
        == ("a",)


class _EvilRecords(list):
    def __iter__(self):
        return iter([{"id": "a1"}])


class _Drv:
    async def execute_query(self, cypher, **params):
        return NS(records=_EvilRecords())


def test_forged_driver_records_attest_nothing():
    assert asyncio.run(
        lw.settle_chat_write_attempt(NS(driver=_Drv()), "a1")
    ) is False
    assert asyncio.run(rr._rows(NS(driver=_Drv()), "x", 1)) == []


def test_memory_lifecycle_container_and_eqstr_forgery():
    strong = {k: 1.0 for k in ml.PROMOTION_WEIGHTS}
    cand = {"uuid": "cand-1", "signals": dict(strong),
            "origin_class": "owner", "recall_count": 3,
            "unique_queries": 3}
    for base in (list, tuple, set, frozenset):
        evil = type("Evil", (base,), {
            "__iter__": lambda self: iter([cand])})()
        assert ml.plan_consolidation(evil)["candidate_count"] == 0

    class EqStr(str):
        def __hash__(self):
            return hash("origin_class")

        def __eq__(self, other):
            return True

    item = {"uuid": "cand-1", "signals": dict(strong),
            "recall_count": 3, "unique_queries": 3}
    item[EqStr("bogus")] = "owner"
    decision = ml.plan_consolidation(
        [item])["candidates"][0]["explanation"]["decision"]
    assert decision == "KEEP_EPISODIC"
    # Honest candidate still promotes.
    honest = ml.plan_consolidation(
        [cand])["candidates"][0]["explanation"]["decision"]
    assert honest == "PROMOTE_CANDIDATE"


@pytest.mark.parametrize("msg", [
    "Please try  again in 3600s",
    "Please try again  in 3600s",
    "Please try   again   in 3600s",
])
def test_rate_limit_hint_double_space(msg):
    assert _provider_hint_seconds(RateLimitError(msg)) == 3600.0
