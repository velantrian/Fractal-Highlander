"""Twin identities in one consolidation plan must promote at most once.

Exact-string dedupe let "ACC"/"acc" and the pure-Cyrillic look-alike
"асс" (а, с, с) of Latin "acc" each promote separately: the same
candidate wearing a case/script twin was counted as new evidence.
Identity elsewhere in Highlander is NFKC+casefold (derived_graph,
migrations, config); the plan now also folds Cyrillic/Greek look-alike
letters to their Latin skeleton for dedupe only. A pure Cyrillic or
Greek id on its own stays valid — only the twin in the same plan is
kept episodic.
"""

from core.memory_lifecycle import PROMOTION_WEIGHTS, plan_consolidation

STRONG = {key: 1 for key in PROMOTION_WEIGHTS}


def _candidate(uuid):
    return {
        "uuid": uuid,
        "signals": dict(STRONG),
        "origin_class": "owner",
        "recall_count": 9,
        "unique_queries": 9,
    }


def _decisions(plan):
    return [c["explanation"]["decision"] for c in plan["candidates"]]


def test_case_twin_promotes_at_most_once():
    plan = plan_consolidation([_candidate("ACC-1"), _candidate("acc-1")])
    assert _decisions(plan) == ["PROMOTE_CANDIDATE", "KEEP_EPISODIC"]
    assert "duplicate" in plan["candidates"][1]["explanation"]["blockers"][0]


def test_pure_cyrillic_lookalike_of_latin_id_is_a_twin():
    # "асс" is Cyrillic а+с+с, rendering as Latin "acc"; "рара" as "papa".
    plan = plan_consolidation([
        _candidate("acc"), _candidate("асс"),
        _candidate("papa"), _candidate("рара"),
    ])
    assert _decisions(plan) == [
        "PROMOTE_CANDIDATE", "KEEP_EPISODIC",
        "PROMOTE_CANDIDATE", "KEEP_EPISODIC",
    ]


def test_greek_lookalike_of_latin_id_is_a_twin():
    # Greek omicron/rho render as Latin o/p.
    plan = plan_consolidation(
        [_candidate("pop"), _candidate("ρορ")])
    assert _decisions(plan) == ["PROMOTE_CANDIDATE", "KEEP_EPISODIC"]


def test_pure_cyrillic_id_alone_still_promotes():
    plan = plan_consolidation([_candidate("память-1"), _candidate("асс")])
    assert _decisions(plan) == ["PROMOTE_CANDIDATE", "PROMOTE_CANDIDATE"]


def test_distinct_ids_are_not_merged():
    plan = plan_consolidation([
        _candidate("cand-1"), _candidate("cand-2"), _candidate("cand-1x"),
    ])
    assert _decisions(plan) == ["PROMOTE_CANDIDATE"] * 3
