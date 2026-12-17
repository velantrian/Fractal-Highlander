"""Model-candidate JSON must not be ambiguous: duplicate keys / NaN.

json.loads is last-wins, so a candidate with a forged first
result/status/quote pair and an honest second pair verified here while
a first-wins auditor of the raw candidate reads the forgery (probe
2026-12-17, same class as settlement link_proof / observer_stage_log).
Ambiguous candidate goes to the repair loop as bad JSON, never attested;
a clean retry still recovers.
"""
import pytest

from core.highlander_agent import HighlanderAgent, Source

SRC = [Source("S1", "The spring flows under the stone tower.")]
GOOD = "The spring flows under the stone tower."

AMBIGUOUS = [
    '{"result":"invented evil","result":"%s","quote":"%s"}' % (GOOD, GOOD),
    '{"status":"unknown","status":"ok","result":"%s","quote":"%s"}' % (GOOD, GOOD),
    '{"result":"%s","quote":"invented","quote":"%s"}' % (GOOD, GOOD),
    '{"result":"%s","quote":"%s","meta":{"a":1,"a":2}}' % (GOOD, GOOD),
    '{"result":"%s","quote":"%s","score":Infinity}' % (GOOD, GOOD),
    '{"result":"%s","quote":"%s","truncated":NaN}' % (GOOD, GOOD),
    '{"result":"%s","quote":"%s","score":-Infinity}' % (GOOD, GOOD),
]


@pytest.mark.parametrize("payload", AMBIGUOUS)
def test_ambiguous_candidate_never_verified(payload):
    agent = HighlanderAgent(lambda packet: payload, SRC)
    result = agent.run("where does the spring flow?")
    assert result.status == "unknown"
    assert result.answer == "unknown"


@pytest.mark.parametrize("payload", AMBIGUOUS)
def test_ambiguous_candidate_repair_recovers(payload):
    answers = iter([payload,
                    '{"result":"%s","quote":"%s"}' % (GOOD, GOOD)])
    agent = HighlanderAgent(lambda packet: next(answers), SRC)
    result = agent.run("where does the spring flow?")
    assert result.status == "verified"
    assert result.attempts == 2


def test_clean_json_and_plain_text_controls():
    for payload in ('{"result":"%s","quote":"%s"}' % (GOOD, GOOD), GOOD):
        agent = HighlanderAgent(lambda packet, p=payload: p, SRC)
        assert agent.run("where does the spring flow?").status == "verified"
