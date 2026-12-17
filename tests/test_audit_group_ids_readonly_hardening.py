"""Read-only enforcement for diagnostics/audit scripts (2026-12-15).

audit_group_ids claimed read-only aggregate counts but executed any
Cypher found in its .cypher file (DETACH DELETE, CREATE, LOAD CSV,
content dump) with no timeout; the sync diagnostics ran session.run
with no per-query timeout and no server READ access mode. A tampered
file or hung statement must not turn an audit into a writer, a content
leak or a hang.
"""
import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def audit():
    return _load("audit_group_ids.py", "audit_group_ids_readonly")


def _load_one(audit, tmp_path, cypher):
    path = tmp_path / "audit.cypher"
    path.write_text(cypher + ";", encoding="utf-8")
    return audit._load_statements(path)


def test_honest_audit_file_still_loads(audit):
    stmts = audit._load_statements(SCRIPTS / "audit_group_ids.cypher")
    assert len(stmts) == 6


@pytest.mark.parametrize("cypher", [
    "MATCH (e:Episodic) DETACH DELETE e RETURN count(*) AS c LIMIT 1",
    "CREATE (x:Evil) RETURN count(*) AS c LIMIT 1",
    "MATCH (e) SET e.group_id='pwned' RETURN count(*) AS c LIMIT 1",
    "MATCH (e) REMOVE e.group_id RETURN count(*) AS c LIMIT 1",
    "MATCH (e) MERGE (x:Y) RETURN count(*) AS c LIMIT 1",
    "CALL db.labels() YIELD label RETURN label LIMIT 10",
    "CALL { CREATE (x) RETURN x } RETURN count(*) AS c LIMIT 1",
    "LOAD CSV FROM 'file:///etc/passwd' AS row RETURN count(*) AS c LIMIT 1",
    "SHOW DATABASES YIELD name RETURN name LIMIT 10",
    "PROFILE MATCH (e) RETURN count(*) AS c LIMIT 1",
    "EXPLAIN MATCH (e) RETURN count(*) AS c LIMIT 1",
    # fullwidth keyword spelling must not hide from the scan
    "ＭＡＴＣＨ (e) ＤＥＬＥＴＥ e RETURN count(*) AS c LIMIT 1",
    # invisible glyph: checked text must equal seen text
    "MATCH (e) RETURN count(*) AS c LIMIT 1\u200b",
])
def test_write_admin_and_disguised_statements_refused(audit, tmp_path, cypher):
    with pytest.raises(ValueError):
        _load_one(audit, tmp_path, cypher)


@pytest.mark.parametrize("cypher", [
    # memory content beside a count is still a content dump
    "MATCH (e) RETURN e.content AS c, count(*) AS n LIMIT 10",
    "MATCH (e) RETURN e, count(*) AS n LIMIT 10",
    "MATCH (e) RETURN count(*) AS n, e AS node LIMIT 10",
    "MATCH (e) RETURN properties(e) AS p, count(*) AS n LIMIT 10",
    "MATCH (e) RETURN e{.*} AS p, count(*) AS n LIMIT 10",
    # no aggregate: row-level audit is not this report
    "MATCH (e) RETURN e.group_id AS g LIMIT 10",
    # unbounded / parameterised limit
    "MATCH (e) RETURN count(*) AS c LIMIT 100000",
    "MATCH (e) RETURN count(*) AS c",
    "MATCH (e) RETURN count(*) AS c LIMIT $n",
])
def test_content_dump_and_unbounded_refused(audit, tmp_path, cypher):
    with pytest.raises(ValueError):
        _load_one(audit, tmp_path, cypher)


@pytest.mark.parametrize("cypher", [
    "MATCH (e:`DELETE`) RETURN count(*) AS c LIMIT 1",
    "MATCH (e) WHERE e.group_id='DELETE' RETURN count(*) AS c LIMIT 1",
    "MATCH (e) RETURN count(*) AS c LIMIT 100",
    "CALL { MATCH (e) RETURN 'Episodic' AS kind, sum(1) AS missing }"
    " RETURN kind, missing LIMIT 10",
    "SHOW INDEXES YIELD name, type RETURN name, type LIMIT 100",
])
def test_honest_read_shapes_accepted(audit, tmp_path, cypher):
    assert len(_load_one(audit, tmp_path, cypher)) == 1


def test_audit_main_bounds_every_await():
    src = (SCRIPTS / "audit_group_ids.py").read_text(encoding="utf-8")
    # bounded_await, not wait_for (2026-12-16 cancel-swallow probe)
    assert src.count("bounded_await(") >= 2
    assert "asyncio.wait_for(" not in src
    # Sync-start split (2026-12-17): ensure_ready/execute_query are
    # started inside try, then bounded_await(pending, _TIMEOUT_S).
    assert "pending = get_graphiti_client().ensure_ready()" in src
    assert "pending = driver.execute_query(stmt)" in src
    assert src.count("bounded_await(pending, _TIMEOUT_S)") >= 2


class _FakeResult:
    def __iter__(self):
        return iter(())

    def single(self):
        return [0]


class _FakeSession:
    def __init__(self, driver):
        self.driver = driver

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def run(self, query):
        self.driver.queries.append(query)
        return _FakeResult()


class _FakeDriver:
    def __init__(self):
        self.queries = []
        self.access_modes = []
        self.closed = False

    def session(self, default_access_mode=None):
        self.access_modes.append(default_access_mode)
        return _FakeSession(self)

    def close(self):
        self.closed = True


@pytest.mark.parametrize("rel,func", [
    ("diagnose_full.py", "run_full_diagnostics"),
    ("diagnose_schema.py", "run_diagnostics"),
    ("graph_health.py", "run_health_check"),
])
def test_sync_diagnostics_read_mode_and_query_timeout(rel, func, monkeypatch):
    from neo4j import READ_ACCESS

    mod = _load(rel, rel[:-3] + "_readonly")
    driver = _FakeDriver()
    monkeypatch.setattr(mod, "neo4j_driver_from_env", lambda: driver)
    getattr(mod, func)()
    assert driver.access_modes == [READ_ACCESS]
    assert driver.queries, rel
    for query in driver.queries:
        assert query.timeout == 30.0, rel
        assert "LIMIT" in query.text or "count(" in query.text, rel
    assert driver.closed
