"""Highlander Agent MVP: mode toggle, verifier, repair, cost guard."""
import pytest

from core.highlander_agent import CostGuard, HighlanderAgent, Source

SRC = [Source("S1", "The spring flows under the stone tower."),
       Source("S2", "Derived summary says the spring is dry.",
              status="interpretation", primary=False)]


def test_mode_switch_persists_until_changed():
    agent = HighlanderAgent(lambda packet: "x", SRC)
    assert agent.apply_mode_command("отвечай только по сути") == "SHORT"
    assert agent.max_output_tokens == 320
    assert agent.apply_mode_command("обычный вопрос") == "SHORT"
    assert agent.apply_mode_command("отвечай в нормальном режиме") == "NORMAL"
    assert agent.max_output_tokens == 2048
    assert agent.apply_mode_command("обычный вопрос") == "NORMAL"
    assert agent.apply_mode_command("Почему коротко замкнуло цепь?") == "NORMAL"
    assert agent.apply_mode_command("/short") == "SHORT"


def test_verified_answer_from_primary_source():
    agent = HighlanderAgent(
        lambda packet: "The spring flows under the stone tower.", SRC)
    result = agent.run("where does the spring flow?")
    assert result.status == "verified"
    assert result.steps[0].source_id == "S1"
    assert result.attempts == 1


def test_derived_memory_is_not_evidence():
    agent = HighlanderAgent(lambda packet: "the spring is dry", SRC)
    result = agent.run("is the spring dry?")
    assert result.status == "unknown"
    assert result.answer == "unknown"


def test_no_source_honest_unknown_without_model_call():
    calls = []
    agent = HighlanderAgent(lambda packet: calls.append(1) or "x", [])
    result = agent.run("anything?")
    assert result.status == "unknown"
    assert calls == []


def test_repair_loop_keeps_error_and_recovers():
    answers = iter(["invented claim",
                    "The spring flows under the stone tower."])
    agent = HighlanderAgent(lambda packet: next(answers), SRC)
    result = agent.run("spring tower?")
    assert result.status == "verified"
    assert result.attempts == 2
    assert agent.journal and not agent.lessons  # experience frozen by default: recorded, not applied


def test_cost_guard_stops_at_budget():
    guard = CostGuard(budget_usd=0.000001)
    agent = HighlanderAgent(
        lambda packet: "The spring flows under the stone tower.", SRC,
        cost_guard=guard)
    result = agent.run("spring tower?")
    assert result.status == "halt"  # HALT is a result, not an exception


def test_short_mode_caps_output():
    agent = HighlanderAgent(lambda packet: "word " * 500, SRC)
    agent.apply_mode_command("только суть")
    result = agent.run("spring tower?")
    assert result.mode == "SHORT"
    assert result.status == "unknown"  # capped candidate not in source


def test_prefix_stable_mode_in_tail():
    from core.highlander_agent import STATIC_PREFIX
    agent = HighlanderAgent(lambda packet: "x", SRC)
    a = agent._packet("q", "g", SRC)
    agent.apply_mode_command("/short")
    b = agent._packet("q", "g", SRC)
    assert a.startswith(STATIC_PREFIX) and b.startswith(STATIC_PREFIX)
    assert "[RUNTIME_MODE: NORMAL]" in a and "[RUNTIME_MODE: SHORT]" in b
