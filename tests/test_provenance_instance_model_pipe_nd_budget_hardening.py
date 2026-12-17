"""Pipe/backslash twins, non-ASCII Nd digits, provenance source budget.

Probed 2026-12-16 (Страж): instance owner "velan\\u0661" and provenance
agent/activity/source carrying U+0661 were accepted -- 580/670 Nd digits
mint a numeric twin of the ASCII id ("ep:\\u0661" beside "ep:1") because
they are NFKC-stable and int()/re \\d parse them as the ASCII number.
Pipe look-alikes (U+00A6/U+2758/U+23D0/U+2016/U+02F7) were accepted by
model_policy/instance/provenance as separator twins ("openai\\u00a6gpt-5"
silently lost reasoning handling, "summary\\u00a6" rerouted to the
expensive model), as were backslash twins U+2216/U+2223 in
instance/provenance. Provenance had no total source-char budget:
100k unique 512-char sources burned tens of seconds in provenance_id
and build_provenance_record validated the same list twice. A source
iterator raising mid-stream propagated its raw message verbatim
(driver URIs/credentials) instead of a type-only error.

Honest ASCII separators ("-", ".", "_", ":", "|", "/" where the module
already allows them) and ASCII digits stay legal.
"""

import pytest

from core import provenance as P
from core import text_utils
from core.instance import get_instance_user_id
from core.model_policy import default_model_for_context, is_reasoning_model

# Pipe-shaped separator twins (incl. the medium/heavy vertical bars and
# the parallel/triple-bar relations, same glyph family as U+2758/U+2016).
PIPE_TWINS = "\u00a6\u2758\u2759\u275a\u23d0\u2016\u02f7\u2225\u2af4"
BACKSLASH_TWINS = "\u2216\u2223"
ALL_TWINS = PIPE_TWINS + BACKSLASH_TWINS
# NFKC-stable non-ASCII decimal digits from several blocks.
ND_DIGITS = "\u0661\u06f1\u0967\u09e7\u0e51\u0ed1\u17e1\u1041\u1811"


def _prov(**over):
    base = dict(kind="ep", source_ids=["ep:1"], activity="act", agent="velan")
    base.update(over)
    return P.provenance_id(**base)


def test_central_pipe_backslash_registries_exist():
    pipe = getattr(text_utils, "IDENTIFIER_PIPE_LOOKALIKES", None)
    backslash = getattr(text_utils, "IDENTIFIER_BACKSLASH_LOOKALIKES", None)
    union = getattr(text_utils, "IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES", None)
    assert pipe is not None and backslash is not None and union is not None
    assert set(PIPE_TWINS) <= set(pipe)
    assert set(BACKSLASH_TWINS) <= set(backslash)
    assert set(union) == set(pipe) | set(backslash)
    # Honest ASCII separators are not twins and stay legal.
    assert "|" not in pipe and "\\" not in backslash


@pytest.mark.parametrize("twin", ALL_TWINS)
def test_pipe_backslash_twins_refused_everywhere(twin, monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", f"velan{twin}x")
    with pytest.raises(RuntimeError):
        get_instance_user_id()
    with pytest.raises(ValueError):
        _prov(agent=f"velan{twin}x")
    with pytest.raises(ValueError):
        _prov(activity=f"act{twin}x")
    with pytest.raises(ValueError):
        _prov(source_ids=[f"ep{twin}1"])
    with pytest.raises(ValueError):
        is_reasoning_model(f"openai{twin}gpt-5")
    with pytest.raises(ValueError):
        default_model_for_context(f"summary{twin}")


@pytest.mark.parametrize("digit", ND_DIGITS)
def test_non_ascii_nd_digit_refused(digit, monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", f"velan{digit}")
    with pytest.raises(RuntimeError):
        get_instance_user_id()
    with pytest.raises(ValueError):
        _prov(agent=f"velan{digit}")
    with pytest.raises(ValueError):
        _prov(activity=f"act{digit}")
    with pytest.raises(ValueError):
        _prov(source_ids=[f"ep:{digit}"])
    with pytest.raises(ValueError):
        P.build_provenance_record(
            kind="ep", source_ids=["ep:1"], activity="act",
            agent=f"velan{digit}")


def test_honest_ascii_separators_and_digits_stay_legal(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "velan-1_x.y:z|w@h+2")
    assert get_instance_user_id() == "velan-1_x.y:z|w@h+2"
    pid = _prov(agent="velan-1_x.y:z|w", activity="act-2_x.y:z|w",
                source_ids=["ep:1-2_x.y|z", "ep:3"])
    assert pid.startswith("prov:ep:")
    record = P.build_provenance_record(
        kind="ep", source_ids=["ep:1-2_x.y|z"], activity="act-2",
        agent="velan-1")
    assert record["provenance_id"].startswith("prov:ep:")
    assert is_reasoning_model("openai|gpt-5") is True
    assert is_reasoning_model("openai/gpt-5") is True
    assert is_reasoning_model("openai\\gpt-5") is True
    assert is_reasoning_model("gpt-5.6-terra") is True
    assert default_model_for_context("summary") == "gpt-5.6-luna"
    assert default_model_for_context("chat-1") == "gpt-5.6-terra"


def _budget():
    budget = getattr(P, "MAX_TOTAL_SOURCE_CHARS", None)
    assert budget is not None, "provenance has no total source-char budget"
    assert 0 < budget <= 4_000_000
    return budget


def _sources_totalling(total):
    """Unique honest ASCII source ids whose lengths sum to ``total``."""
    sources, remaining, i = [], total, 0
    while remaining > 512:
        sources.append(f"s{i:06d}" + "x" * 505)  # exactly 512 chars
        remaining -= 512
        i += 1
    if remaining:
        sources.append("r" + "y" * (remaining - 1))
    assert sum(len(s) for s in sources) == total
    return sources


def test_source_char_budget_exact_boundary():
    budget = _budget()
    at_budget = _sources_totalling(budget)
    pid = _prov(source_ids=at_budget)
    assert pid.startswith("prov:ep:")
    record = P.build_provenance_record(
        kind="ep", source_ids=at_budget, activity="act", agent="velan")
    assert record["provenance_id"] == pid
    over = _sources_totalling(budget + 1)
    with pytest.raises(ValueError, match="total"):
        _prov(source_ids=over)
    with pytest.raises(ValueError, match="total"):
        P.build_provenance_record(
            kind="ep", source_ids=over, activity="act", agent="velan")


def test_source_budget_stops_iterator_early():
    budget = _budget()
    yielded = 0

    def gen():
        nonlocal yielded
        for i in range(20_000):
            yielded += 1
            yield f"s{i:06d}" + "x" * 505

    with pytest.raises(ValueError, match="total"):
        _prov(source_ids=gen())
    # Fail closed at the budget, not after scanning the whole stream.
    assert yielded <= budget // 512 + 2


def test_duplicate_sources_do_not_consume_budget():
    _budget()
    record = P.build_provenance_record(
        kind="ep", source_ids=["s" + "x" * 511] * 5_000,
        activity="act", agent="velan")
    assert record["source_ids"] == ["s" + "x" * 511]


def test_source_iterator_error_is_type_only_no_echo():
    def gen():
        yield "ep:1"
        raise RuntimeError("bolt://user:SECRET@host:7687")

    with pytest.raises(ValueError) as excinfo:
        _prov(source_ids=gen())
    message = str(excinfo.value)
    assert "SECRET" not in message and "bolt" not in message
    assert "RuntimeError" in message  # type only, no raw text
    assert excinfo.value.__cause__ is None


def test_source_iterable_iter_error_is_type_only_no_echo():
    class Exploding:
        def __iter__(self):
            raise ValueError("bolt://user:SECRET@host:7687")

    with pytest.raises(ValueError) as excinfo:
        _prov(source_ids=Exploding())
    assert "SECRET" not in str(excinfo.value)
    with pytest.raises(TypeError):
        _prov(source_ids=42)
