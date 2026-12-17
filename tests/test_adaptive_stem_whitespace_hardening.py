"""Adaptive routing stem-prefilter whitespace hardening (2026-12-16).

Probed: the trailing-space stems in _DEEP_STEMS ("kill ", "ring ",
"rm -"...) only spell the ASCII-space form, while the patterns they
gate match any \\s+ run. "kill\\tthe process", "ring\\nAnna",
"fire\\tAnna", "sell\\tmy car" and "rm  -rf" contained no stem, so
classify() skipped the deep regexes and answered fast unchecked
(18/18 holes). The boundary-anchored _SPACE_STEM_RE now covers every
whitespace spelling of exactly those stems; look-alike benign words
("during", "admin", "skill", "firefox", "seller") must stay fast.
"""
import pytest

from core.adaptive_answer import Route, classify


@pytest.mark.parametrize("query", [
    "kill\tthe process",
    "kill\nthe process",
    "kill\x0bthe process",
    "kill\x85the process",
    "ring\tAnna",
    "ring\nAnna",
    "ring\u2028Anna",
    "phone\tAnna",
    "phone\nAnna",
    "dm\tAnna",
    "dm\nAnna",
    "fire\tAnna",
    "hire\nAnna",
    "sell\tmy car",
    "sell\nour house",
    "rm  -rf /tmp/x",
    "rm\t-rf /tmp/x",
    "rm\n-rf /tmp/x",
    # ASCII-space originals stay deep.
    "kill the process",
    "ring Anna",
    "rm -rf /tmp/x",
])
def test_whitespace_spellings_route_deep(query):
    decision = classify(query)
    assert decision.route is Route.DEEP_FIRST
    assert "irreversible_or_outward_action" in decision.reasons


@pytest.mark.parametrize("query", [
    # The trailing space existed so these never gate the regexes;
    # the boundary anchor must keep them fast on every whitespace.
    "during the meeting explain the plan",
    "during\tthe meeting explain the plan",
    "admin\tsettings and skill\tlevels",
    "firefox\nsettings and seller\tpage",
    "telephone\nnumbers in the book",
    "pay attention",
    "не удаляй файл, просто объясни",
])
def test_benign_lookalikes_stay_fast(query):
    assert classify(query).route is Route.FAST
