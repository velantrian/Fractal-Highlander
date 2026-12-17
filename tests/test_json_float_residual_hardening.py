"""Float underflow/overflow residual: every strict JSON parser.

Probe 2026-12-17 (twice, identical): parse_constant stopped only
NaN/Infinity spellings in the remaining parsers. A model candidate
carrying "truncated": 1e-999 underflowed to 0.0 (falsy) and
verified instead of need_more; "score": 1e999 overflowed to inf
and verified; the MCP frame parser returned inf/0.0; an embedding
cache component 1e-999 silently loaded as 0.0. memory_import had
been closed the same night; this closes the class at the root --
core.text_utils.strict_json_float wired into every json.loads /
json.load outside tests/experiments (AST-pinned below so a future
parser cannot silently re-open it). Honest 0.0 / 0e999 / subnormal
5e-324 stay legal; the embedding cache keeps its per-entry skip
contract (bad entry skipped, honest neighbour survives).
"""
import ast
from pathlib import Path

import pytest

from core.embeddings import EmbeddingCache
from core.highlander_agent import HighlanderAgent, Source
from core.text_utils import strict_json_float
from mcp_server.server import _loads

SRC = [Source("S1", "The spring flows under the stone tower.")]
GOOD = "The spring flows under the stone tower."


@pytest.mark.parametrize("literal", ["1e-999", "-1e-999", "1E-999",
                                     "0.1e-998", "5e-3240",
                                     "1e999", "-1e999", "1.5e400"])
def test_strict_json_float_refuses_re_meaned_literals(literal):
    with pytest.raises(ValueError):
        strict_json_float(literal)


@pytest.mark.parametrize("literal,value", [
    ("0.0", 0.0), ("-0.0", -0.0), ("0e999", 0.0), ("0.00e-999", 0.0),
    ("0.5", 0.5), ("1e-300", 1e-300), ("5e-324", 5e-324),
    ("1.7976931348623157e308", 1.7976931348623157e308),
])
def test_strict_json_float_honest_literals_unchanged(literal, value):
    assert strict_json_float(literal) == value


@pytest.mark.parametrize("payload", [
    '{"result":"%s","quote":"%s","truncated":1e-999}' % (GOOD, GOOD),
    '{"result":"%s","quote":"%s","truncated":-1e-999}' % (GOOD, GOOD),
    '{"result":"%s","quote":"%s","score":1e999}' % (GOOD, GOOD),
    '{"result":"%s","quote":"%s","meta":{"x":1e-999}}' % (GOOD, GOOD),
])
def test_agent_re_meaned_candidate_never_verified(payload):
    agent = HighlanderAgent(lambda packet: payload, SRC)
    result = agent.run("where does the spring flow?")
    assert result.status == "unknown"
    assert result.answer == "unknown"


def test_agent_repair_recovers_and_controls_stay():
    bad = '{"result":"%s","quote":"%s","truncated":1e-999}' % (GOOD, GOOD)
    answers = iter([bad, '{"result":"%s","quote":"%s"}' % (GOOD, GOOD)])
    agent = HighlanderAgent(lambda packet: next(answers), SRC)
    result = agent.run("where does the spring flow?")
    assert result.status == "verified"
    assert result.attempts == 2
    for payload in (
            '{"result":"%s","quote":"%s","truncated":0.0}' % (GOOD, GOOD),
            '{"result":"%s","quote":"%s","score":0.5}' % (GOOD, GOOD),
            '{"result":"%s","quote":"%s","score":5e-324}' % (GOOD, GOOD)):
        agent = HighlanderAgent(lambda packet, p=payload: p, SRC)
        assert agent.run("where does the spring flow?").status == "verified"
    agent = HighlanderAgent(
        lambda packet: '{"result":"%s","quote":"%s","truncated":true}'
        % (GOOD, GOOD), SRC)
    assert agent.run("where does the spring flow?").status == "unknown"


@pytest.mark.parametrize("literal", ["1e-999", "1e999", "-1e999"])
def test_mcp_frame_float_refused(literal):
    with pytest.raises(ValueError):
        _loads(('{"x":%s}' % literal).encode())


@pytest.mark.parametrize("literal,value", [("0.0", 0.0), ("0.5", 0.5),
                                           ("5e-324", 5e-324)])
def test_mcp_frame_honest_float_unchanged(literal, value):
    assert _loads(('{"x":%s}' % literal).encode())["x"] == value


def _cache(tmp_path, text):
    path = tmp_path / "cache.json"
    path.write_text(text, encoding="utf-8")
    return EmbeddingCache(cache_file=path, max_size=10)


@pytest.mark.parametrize("literal", ["1e-999", "1e999"])
def test_embedding_bad_float_entry_skipped_neighbour_survives(
        tmp_path, literal):
    cache = _cache(tmp_path,
                   '{"m:bad": [%s, 1.0], "m:good": [0.5]}' % literal)
    retained, _ = cache._load_from_disk()
    assert [e.embedding for e in retained.values()] == [[0.5]]


def test_embedding_subnormal_component_unchanged(tmp_path):
    cache = _cache(tmp_path, '{"m:k": [5e-324, 1.0]}')
    retained, _ = cache._load_from_disk()
    assert [e.embedding for e in retained.values()] == [[5e-324, 1.0]]


def test_every_production_json_parser_wires_parse_float():
    root = Path(__file__).resolve().parent.parent
    offenders = []
    for base in ("core", "experience", "queries", "layers", "api",
                 "mcp_server", "scripts"):
        paths = sorted((root / base).rglob("*.py"))
        for path in paths:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if (isinstance(func, ast.Attribute)
                        and func.attr in ("loads", "load")
                        and isinstance(func.value, ast.Name)
                        and func.value.id == "json"):
                    if not any(kw.arg == "parse_float"
                               for kw in node.keywords):
                        offenders.append(
                            f"{path.relative_to(root)}:{node.lineno}")
    for name in ("main.py", "app.py", "simple_chat_agent.py"):
        path = root / name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (isinstance(func, ast.Attribute)
                    and func.attr in ("loads", "load")
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "json"):
                if not any(kw.arg == "parse_float" for kw in node.keywords):
                    offenders.append(f"{name}:{node.lineno}")
    assert offenders == []
