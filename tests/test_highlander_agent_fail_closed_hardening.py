"""Highlander Agent fail-closed hardening (2026-12-15 autonomous run).

Each test pins a reproduced hole: NaN/negative cost guard, interpretation
leaking into a conflict, denial-quoted claim verifying, duplicate
source_id twins, model crash escaping the cycle, cumulative cost labelled
as per-run, oversized SHORT candidate, unbounded journal, /shortXYZ.
"""
import pytest

from core.highlander_agent import CostGuard, HighlanderAgent, Source

SRC = [Source("S1", "Alpha beta gamma delta.")]


def test_cost_guard_rejects_nan_inf_negative_and_bool():
    for kwargs in ({"budget_usd": float("nan")},
                   {"budget_usd": float("inf")},
                   {"input_price": -5.0},
                   {"budget_usd": True}):
        with pytest.raises(ValueError):
            CostGuard(**kwargs)
    guard = CostGuard()
    with pytest.raises(ValueError):
        guard.estimate(-10**9, 0, 0)
    assert guard.estimate(100, 10**9, 0) >= 0  # cached clamped to input


def test_conflict_expansion_never_pulls_interpretation():
    sources = [Source("S1", "Alpha beta gamma delta.", conflict_key="k"),
               Source("S2", "Alpha beta secret interpretation.",
                      status="interpretation", primary=False,
                      conflict_key="k")]
    agent = HighlanderAgent(lambda packet: "Alpha beta gamma delta.",
                            sources)
    result = agent.run("alpha beta?")
    assert result.status == "verified"
    assert "secret" not in result.answer
    assert result.sources_used == ["S1"]


def test_denial_quoted_claim_does_not_verify():
    src = [Source("S1", "It is false that the spring is dry today.")]
    assert HighlanderAgent.verify("the spring is dry today", src)[0] \
        == "unknown"
    src_ru = [Source("S1", "Неверно, что родник пересох этим летом.")]
    assert HighlanderAgent.verify("родник пересох этим летом",
                                  src_ru)[0] == "unknown"


def test_duplicate_source_id_twins_are_contradicted():
    sources = [Source("S1", "Alpha beta gamma delta."),
               Source("S1", "Alpha beta epsilon zeta.")]
    agent = HighlanderAgent(lambda packet: "Alpha beta epsilon zeta.",
                            sources)
    result = agent.run("alpha beta?")
    assert result.status == "contradicted"
    assert result.attempts == 0


def test_model_exception_is_journaled_unknown_not_crash():
    def boom(packet):
        raise RuntimeError("provider down")

    agent = HighlanderAgent(boom, SRC, max_attempts=2)
    result = agent.run("alpha beta?")
    assert result.status == "unknown"
    assert result.answer == "unknown"
    assert result.attempts == 2
    assert [e["status"] for e in agent.journal] == ["model_error"] * 2


def test_estimated_cost_is_per_run_not_cumulative():
    agent = HighlanderAgent(lambda packet: "Alpha beta gamma delta.", SRC)
    first = agent.run("alpha beta?").estimated_cost_usd
    second = agent.run("alpha beta?").estimated_cost_usd
    assert first > 0
    assert second == pytest.approx(first)


def test_oversized_short_candidate_never_truncate_verifies():
    long_text = ("The spring flows under the stone tower "
                 + " ".join(["filler"] * 80)
                 + " but this is not true at all.")
    agent = HighlanderAgent(lambda packet: long_text,
                            [Source("S1", long_text)])
    agent.apply_mode_command("/short")
    result = agent.run("spring tower?")
    assert result.status == "unknown"
    assert any(e["status"] == "oversized_candidate"
               for e in agent.journal)


def test_slash_command_needs_word_boundary():
    agent = HighlanderAgent(lambda packet: "x", [])
    assert agent.apply_mode_command("/shortXYZ please") == "NORMAL"
    assert agent.apply_mode_command("/short") == "SHORT"
    assert agent.apply_mode_command("/normalXYZ") == "SHORT"


def test_journal_is_bounded():
    agent = HighlanderAgent(lambda packet: "x", [])
    for i in range(1100):
        agent._append_bounded(agent.journal, {"i": i})
    assert len(agent.journal) == 1024
    assert agent.journal[-1] == {"i": 1099}


def test_source_snapshot_ignores_later_mutation():
    source = Source("S1", "Alpha beta gamma delta.")
    agent = HighlanderAgent(lambda packet: "Alpha beta gamma delta.",
                            [source])
    source.text = "Alpha beta rewritten after construction."
    assert agent.run("alpha beta?").status == "verified"
