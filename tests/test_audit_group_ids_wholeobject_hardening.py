"""Whole-object / bracket-content holes in audit_group_ids (2026-12-17).

The aggregate audit refused a bare RETURN of a bound variable and
n.content, but collect(n), [n], {node: n}, CASE ... THEN n, keys(n),
n['content'] and n.`content` all passed beside a count, turning the
read-only group audit into a memory-content dump. LIMIT 0 also passed
despite the stated 1..100 bound.
"""
import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


@pytest.fixture(scope="module")
def audit():
    spec = importlib.util.spec_from_file_location(
        "audit_group_ids_wholeobject", SCRIPTS / "audit_group_ids.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("cypher", [
    "MATCH (n) RETURN count(*), collect(n) LIMIT 10",
    "MATCH (n)-[r]->(m) RETURN count(*), collect(r) LIMIT 10",
    "MATCH (n) RETURN count(*), [n] LIMIT 10",
    "MATCH (n) RETURN count(*), {node: n} LIMIT 10",
    "MATCH (n) RETURN count(*), CASE WHEN true THEN n END LIMIT 10",
    "MATCH (n) RETURN count(*), keys(n) LIMIT 10",
    "MATCH (n) WITH n AS x RETURN collect(x), count(*) LIMIT 10",
    "MATCH (n) RETURN count(*), collect(n['content']) LIMIT 10",
    'MATCH (n) RETURN count(*), collect(n["fact"]) LIMIT 10',
    "MATCH (n) RETURN count(*), n.`content` LIMIT 10",
    "MATCH (n) RETURN n[$k], count(*) LIMIT 10",
    "MATCH (n) RETURN count(*) LIMIT 0",
])
def test_whole_object_and_bracket_content_refused(audit, cypher):
    with pytest.raises(ValueError):
        audit._validate_read_only(cypher)


@pytest.mark.parametrize("cypher", [
    "MATCH (n) RETURN n.group_id, count(*) LIMIT 10",
    "MATCH (n) RETURN count(n), count(DISTINCT n) LIMIT 10",
    "MATCH (n) RETURN collect(n.group_id), count(*) LIMIT 10",
    "MATCH (n) RETURN n['group_id'], count(*) LIMIT 10",
    "MATCH (n) WITH n.group_id AS g RETURN g, count(*) LIMIT 10",
    "MATCH (n) WHERE n.group_id='DELETE' RETURN count(*) LIMIT 10",
])
def test_honest_scalar_shapes_accepted(audit, cypher):
    audit._validate_read_only(cypher)


def test_honest_audit_file_still_loads(audit):
    assert len(audit._load_statements(
        SCRIPTS / "audit_group_ids.cypher")) == 6
