import asyncio
from types import SimpleNamespace

import pytest

from core.migrations import Migration, _split_cypher, apply_migrations, load_migrations


def test_splitter_respects_literals_and_comments():
    assert _split_cypher("CREATE (n {name:'a; b'}); CREATE (m);") == [
        "CREATE (n {name:'a; b'})", "CREATE (m)"]
    assert _split_cypher("CREATE (n {text:'l1\n// keep\nl2'});") == [
        "CREATE (n {text:'l1\n// keep\nl2'})"]
    assert _split_cypher("CREATE (n) // trailing; x\n; /* ; */ CREATE (m)") == [
        "CREATE (n)", "CREATE (m)"]
    assert _split_cypher(r"CREATE (n {name:'it\'s; ok'});") == [r"CREATE (n {name:'it\'s; ok'})"]
    with pytest.raises(ValueError):
        _split_cypher("CREATE (n {name:'open});")
    with pytest.raises(ValueError):
        _split_cypher("/* open CREATE (n);")


def test_migration_validation_rejects_per_character_and_bad_ids():
    with pytest.raises(TypeError):
        Migration("001.cypher", "abc", "CREATE (x)")
    for bad in ["", " 001.cypher", "a/b.cypher", "a\nb.cypher"]:
        with pytest.raises(ValueError):
            Migration(bad, "abc", ["CREATE (x)"])
    with pytest.raises(ValueError):
        Migration("001.cypher", "abc", ["  "])


class _Driver:
    """Stateful fake: ledger rows + claim semantics."""
    def __init__(self, ledger=None, fail_on=None):
        self.ledger = ledger or {}
        self.calls = []
        self.fail_on = fail_on
    async def execute_query(self, query, **kw):
        self.calls.append(query)
        if "MATCH (m:Migration) RETURN" in query:
            return SimpleNamespace(records=[
                {"id": k, "checksum": v.get("checksum"), "status": v.get("status"),
                 "applied_at": v.get("applied_at")} for k, v in self.ledger.items()])
        if "MERGE (m:Migration" in query:
            row = self.ledger.setdefault(kw["id"], {
                "checksum": kw["checksum"], "status": "applying",
                "claim_token": kw["token"]})
            return SimpleNamespace(records=[{
                "status": row.get("status"), "claim_token": row.get("claim_token"),
                "checksum": row.get("checksum")}])
        if "SET m.status = 'applied'" in query:
            row = self.ledger[kw["id"]]
            assert row["claim_token"] == kw["token"]
            row.update(status="applied", applied_at=kw["ts"]); row.pop("claim_token")
            return SimpleNamespace(records=[{"id": kw["id"]}])
        if self.fail_on and self.fail_on in query:
            raise RuntimeError("boom")
        return SimpleNamespace(records=[])


def _g(driver):
    return SimpleNamespace(driver=driver)


def test_duplicate_and_unordered_rejected_before_any_query():
    d = _Driver()
    with pytest.raises(ValueError):
        asyncio.run(apply_migrations(_g(d), migrations=[
            Migration("001.cypher", "a", ["CREATE (n)"]),
            Migration("001.cypher", "b", ["CREATE (m)"])]))
    with pytest.raises(ValueError):
        asyncio.run(apply_migrations(_g(d), migrations=[
            Migration("002.cypher", "a", ["CREATE (n)"]),
            Migration("001.cypher", "b", ["CREATE (m)"])]))
    assert d.calls == []


def test_claim_then_apply_and_unknown_applied_reported():
    d = _Driver({"099_gone.cypher": {"checksum": "x", "status": "applied"}})
    result = asyncio.run(apply_migrations(_g(d), migrations=[
        Migration("001.cypher", "a", ["CREATE (n)", "CREATE (m)"])]))
    assert result == {"applied": 1, "skipped": 0, "total": 1,
                      "unknown_applied": ["099_gone.cypher"]}
    assert d.ledger["001.cypher"]["status"] == "applied"
    # second run skips, statements not re-run
    before = list(d.calls)
    result = asyncio.run(apply_migrations(_g(d), migrations=[
        Migration("001.cypher", "a", ["CREATE (n)", "CREATE (m)"])]))
    assert result["skipped"] == 1
    assert "CREATE (n)" not in d.calls[len(before):]


def test_partial_failure_leaves_claim_and_retry_refuses_rerun():
    d = _Driver(fail_on="CREATE (bad)")
    mig = [Migration("001.cypher", "a", ["CREATE (ok)", "CREATE (bad)"])]
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(apply_migrations(_g(d), migrations=mig))
    assert d.ledger["001.cypher"]["status"] == "applying"
    d.fail_on = None
    with pytest.raises(RuntimeError, match="partially applied"):
        asyncio.run(apply_migrations(_g(d), migrations=mig))
    assert d.calls.count("CREATE (ok)") == 1  # prefix never re-executed


def test_real_migration_files_load():
    migs = load_migrations()
    assert [m.migration_id for m in migs] == sorted(m.migration_id for m in migs)
    assert all(m.statements for m in migs)
    assert sum(len(m.statements) for m in migs) >= 10
