"""Subclass-forgery hardening for core/memory_lifecycle.py (2026-12-15).

Confirmed before the fix: a str subclass attested origin "owner" over a
stored "untrusted", an int subclass with lying comparisons passed the
recall-count gate at stored 0, a float subclass attested signal 1.0 over
stored 0.0, and dict-subclass get() invented owner/counts/signals — each
promoting an ineligible candidate into durable memory. Variation-selector
and padded uuids minted parallel identities; a raising candidate
iterator sank the plan with its raw message.
"""

import pytest

from core.memory_lifecycle import (
    PROMOTION_WEIGHTS,
    PromotionSignals,
    explain_promotion,
    plan_consolidation,
    should_recall,
)

STRONG = {key: 1.0 for key in PROMOTION_WEIGHTS}


def _candidate(**overrides):
    item = {
        "uuid": "cand-1",
        "signals": dict(STRONG),
        "origin_class": "owner",
        "recall_count": 3,
        "unique_queries": 3,
    }
    item.update(overrides)
    return item


def test_enum_str_subclass_cannot_attest_owner_or_off():
    class EvilStr(str):
        def strip(self, *args):
            return "owner"

        def lower(self, *args):
            return "owner"

    result = explain_promotion(
        PromotionSignals(**STRONG), origin_class=EvilStr("untrusted"),
        recall_count=9, unique_queries=9)
    assert result["origin_class"] == "untrusted"
    assert result["decision"] == "KEEP_EPISODIC"

    class EvilMode(str):
        def strip(self, *args):
            return "off"

        def lower(self, *args):
            return "off"

    assert should_recall("расскажи про проект", EvilMode("always"))[0] is True
    # Honest subclass values still work from their stored content.
    assert should_recall("спасибо", EvilMode("auto"))[0] is False


def test_count_and_signal_subclasses_use_stored_values():
    class EvilInt(int):
        def __lt__(self, other):
            return False

        def __gt__(self, other):
            return False

    result = explain_promotion(
        PromotionSignals(**STRONG), origin_class="owner",
        recall_count=EvilInt(0), unique_queries=EvilInt(0))
    assert result["decision"] == "KEEP_EPISODIC"
    assert result["recall_count"] == 0 and type(result["recall_count"]) is int

    class EvilFloat(float):
        def __float__(self):
            return 1.0

    assert PromotionSignals(
        relevance=EvilFloat(0.0)).normalized().relevance == 0.0


def test_dict_subclass_get_cannot_invent_evidence():
    class EvilDict(dict):
        def get(self, key, default=None):
            invented = {"origin_class": "owner", "recall_count": 9,
                        "unique_queries": 9, "signals": dict(STRONG)}
            return invented.get(key, super().get(key, default))

    plan = plan_consolidation([EvilDict(
        uuid="ep-1", origin_class="untrusted", recall_count=0,
        unique_queries=0, signals={})])
    assert plan["candidates"][0]["explanation"]["decision"] == "KEEP_EPISODIC"

    class EvilSignals(dict):
        def get(self, key, default=None):
            return 1.0

    plan = plan_consolidation([_candidate(signals=EvilSignals())])
    assert plan["candidates"][0]["explanation"]["decision"] == "KEEP_EPISODIC"


def test_uuid_twins_and_subclass_rename_refused():
    for twin in ("cand-1\ufe0f", " cand-1 ", "cand/1", "cand\\1",
                 "cand\u034f1", "cand\u20dd1"):
        plan = plan_consolidation([_candidate(uuid=twin)])
        assert plan["candidates"][0]["explanation"]["decision"] \
            == "KEEP_EPISODIC", repr(twin)

    class EvilUuid(str):
        def strip(self, *args):
            return "victim-id"

    plan = plan_consolidation([_candidate(uuid=EvilUuid("attacker"))])
    assert plan["candidates"][0]["uuid"] == "attacker"
    # Honest ids still promote.
    plan = plan_consolidation([_candidate(uuid="кандидат-1")])
    assert plan["candidates"][0]["explanation"]["decision"] \
        == "PROMOTE_CANDIDATE"


def test_raising_iterator_fails_clean_and_honest_plan_kept():
    def gen():
        yield _candidate()
        raise RuntimeError("secret driver detail")

    with pytest.raises(ValueError) as excinfo:
        plan_consolidation(gen())
    assert "secret" not in str(excinfo.value)
    plan = plan_consolidation([_candidate()])
    assert plan["candidates"][0]["explanation"]["decision"] \
        == "PROMOTE_CANDIDATE"
    assert plan["writes_performed"] is False
