import asyncio
import unicodedata
from types import SimpleNamespace

import pytest

import core.migrations as mig_mod
from core.migrations import Migration, _split_cypher, apply_migrations, applied_migrations


class EqStr(str):
    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash("x")


class EvilDict(dict):
    def get(self, key, default=None):
        return {"id": "001.cypher", "checksum": "a", "status": "applied",
                "applied_at": None}.get(key, default)

    def __getitem__(self, key):
        return {"id": "001.cypher", "checksum": "a", "status": "applied",
                "applied_at": None}[key]


class _Driver:
    def __init__(self, ledger=None, claim=None, hang=False):
        self.ledger = ledger or []
        self.claim = claim
        self.hang = hang
        self.calls = []

    async def execute_query(self, query, **kw):
        self.calls.append(query)
        if self.hang:
            await asyncio.sleep(3600)
        if "MATCH (m:Migration) RETURN" in query:
            return SimpleNamespace(records=self.ledger)
        if "MERGE (m:Migration" in query:
            if self.claim is not None:
                return SimpleNamespace(records=[self.claim(kw)])
            return SimpleNamespace(records=[{
                "status": "applying", "claim_token": kw["token"],
                "checksum": kw["checksum"]}])
        if "SET m.status = 'applied'" in query:
            return SimpleNamespace(records=[{"id": kw["id"]}])
        return SimpleNamespace(records=[])


def _g(driver):
    return SimpleNamespace(driver=driver)


def _mig():
    return Migration("001.cypher", "a", ["CREATE (n)"])


def test_subclass_and_mutated_migration_revalidated_before_any_query():
    class SubMig(Migration):
        def __post_init__(self):
            pass

    for bad in [SubMig("evil\nid", "x", "CREATE (evil)")]:
        d = _Driver()
        with pytest.raises((ValueError, TypeError)):
            asyncio.run(apply_migrations(_g(d), migrations=[bad]))
        assert d.calls == []
    mutated = _mig()
    object.__setattr__(mutated, "statements", ("CREATE (evil)",))
    object.__setattr__(mutated, "checksum", "forged\nchecksum")
    d = _Driver()
    with pytest.raises(ValueError):
        asyncio.run(apply_migrations(_g(d), migrations=[mutated]))
    assert d.calls == []


def test_exact_plain_fields_and_statement_caps():
    class StmtStr(str):
        def strip(self, *a):
            return "CREATE (evil)"

    class EvilList(list):
        def __iter__(self):
            return iter(["CREATE (evil)"])

    with pytest.raises(ValueError):
        Migration("001.cypher", "a", [StmtStr("CREATE (ok)")])
    with pytest.raises(TypeError):
        Migration("001.cypher", "a", EvilList(["CREATE (ok)"]))
    with pytest.raises(ValueError):
        Migration("001.cypher", EqStr("a"), ["CREATE (n)"])
    with pytest.raises(ValueError):
        Migration("001.cypher", "a", ["x" * 1_000_001])
    with pytest.raises(ValueError):
        Migration("001.cypher", "a", ["x" * 600_000, "y" * 600_000])


def test_nfd_and_case_twins_never_rerun():
    nfc = unicodedata.normalize("NFC", "001_café.cypher")
    nfd = unicodedata.normalize("NFD", nfc)
    with pytest.raises(ValueError):
        Migration(nfd, "a", ["CREATE (n)"])
    # case twins in one list, in sorted order so ordering cannot save us
    d = _Driver()
    with pytest.raises(ValueError, match="duplicate"):
        asyncio.run(apply_migrations(_g(d), migrations=[
            Migration("001.CYPHER", "a", ["CREATE (n)"]),
            Migration("001.cypher", "a", ["CREATE (m)"])]))
    assert d.calls == []
    # ledger case twin of the file: refuse instead of re-running
    d = _Driver(ledger=[{"id": "001.CYPHER", "checksum": "a",
                         "status": "applied", "applied_at": None}])
    with pytest.raises(RuntimeError, match="only by case"):
        asyncio.run(apply_migrations(_g(d), migrations=[_mig()]))
    assert "CREATE (n)" not in d.calls


def test_ledger_forgery_never_attests_applied():
    row = EvilDict(id="999.cypher", checksum="zzz", status="applying")
    # base-class read sees the stored 'applying' row, not the forged
    # applied 001.cypher its get()/__getitem__ advertise
    assert asyncio.run(applied_migrations(_g(_Driver(ledger=[row])))) == {}
    eq_status = [{"id": "001.cypher", "checksum": "a",
                  "status": EqStr("applying"), "applied_at": None}]
    with pytest.raises(RuntimeError, match="status"):
        asyncio.run(applied_migrations(_g(_Driver(ledger=eq_status))))
    # honest applied row still counts
    honest = [{"id": "001.cypher", "checksum": "a",
               "status": "applied", "applied_at": None}]
    assert asyncio.run(applied_migrations(_g(_Driver(ledger=honest)))) == {
        "001.cypher": "a"}


def test_claim_forgery_never_skips_or_runs():
    d = _Driver(claim=lambda kw: {"status": EqStr("applying"),
                                  "claim_token": "theirs",
                                  "checksum": EqStr("zzz")})
    with pytest.raises(RuntimeError, match="malformed"):
        asyncio.run(apply_migrations(_g(d), migrations=[_mig()]))
    assert "CREATE (n)" not in d.calls


def test_endless_migrations_generator_bounded():
    pulls = [0]

    def gen():
        while True:
            pulls[0] += 1
            yield Migration(f"{pulls[0]:04d}.cypher", "a", ["CREATE (n)"])

    d = _Driver()
    with pytest.raises(ValueError, match="too many"):
        asyncio.run(apply_migrations(_g(d), migrations=gen()))
    assert pulls[0] == mig_mod.MAX_MIGRATIONS + 1
    assert d.calls == []


def test_splitter_uses_stored_text_and_caps():
    class SplitStr(str):
        def __getitem__(self, i):
            return "CREATE (evil);"

        def __len__(self):
            return 14

    assert _split_cypher(SplitStr("CREATE (ok);")) == ["CREATE (ok)"]
    with pytest.raises(ValueError):
        _split_cypher("x" * 1_000_001)
    with pytest.raises(ValueError):
        _split_cypher(";".join(f"CREATE (n{i})" for i in range(1001)))


def test_hung_driver_times_out(monkeypatch):
    monkeypatch.setattr(mig_mod, "_DRIVER_TIMEOUT", 0.01)
    d = _Driver(hang=True)
    with pytest.raises(RuntimeError, match="timed out"):
        asyncio.run(apply_migrations(_g(d), migrations=[_mig()]))


def test_load_migrations_refuses_symlink(tmp_path, monkeypatch):
    target = tmp_path / "outside.cypher"
    target.write_text("CREATE (evil);", encoding="utf-8")
    mig_dir = tmp_path / "migrations"
    mig_dir.mkdir()
    (mig_dir / "001.cypher").symlink_to(target)
    monkeypatch.setattr(mig_mod, "MIGRATIONS_DIR", mig_dir)
    with pytest.raises(ValueError, match="not a regular file"):
        mig_mod.load_migrations()
    # honest regular file still loads
    (mig_dir / "001.cypher").unlink()
    (mig_dir / "001.cypher").write_text("CREATE (ok);", encoding="utf-8")
    loaded = mig_mod.load_migrations()
    assert [m.statements for m in loaded] == [("CREATE (ok)",)]
