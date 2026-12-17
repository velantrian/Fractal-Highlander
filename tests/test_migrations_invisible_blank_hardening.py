"""migrations invisible/blank-twin hardening (2026-12-15 cycle).

A blank glyph (braille blank, Hangul filler, object replacement),
private-use (Co) or noncharacter (Cn) suffix rendered "001.cypher"
identically yet ledger-matched as a different migration, so its
statements re-ran in a parallel namespace; an invisible-only id or
checksum attested as a real one.
"""
import asyncio
from types import SimpleNamespace

import pytest

from core.migrations import Migration, apply_migrations, applied_migrations

BLANKS = [
    "\u034f",  # combining grapheme joiner
    "\u115f",  # Hangul choseong filler
    "\u1160",  # Hangul jungseong filler
    "\u17b4",  # Khmer vowel inherent aq
    "\u17b5",  # Khmer vowel inherent aa
    "\u2800",  # braille pattern blank
    "\u3164",  # Hangul filler
    "\uffa0",  # halfwidth Hangul filler
    "\ufffc",  # object replacement character
    "\ue000",  # private use (Co)
    "\U000f0000",  # private use, plane 15 (Co)
    "\ufdd0",  # noncharacter (Cn)
    "\ufffe",  # noncharacter (Cn)
]


class _Driver:
    def __init__(self, ledger=None):
        self.ledger = ledger or []
        self.calls = []

    async def execute_query(self, query, **kw):
        self.calls.append(query)
        if "MATCH (m:Migration) RETURN" in query:
            return SimpleNamespace(records=self.ledger)
        if "MERGE (m:Migration" in query:
            return SimpleNamespace(records=[{
                "status": "applying", "claim_token": kw["token"],
                "checksum": kw["checksum"]}])
        if "SET m.status = 'applied'" in query:
            return SimpleNamespace(records=[{"id": kw["id"]}])
        return SimpleNamespace(records=[])


def _g(driver):
    return SimpleNamespace(driver=driver)


@pytest.mark.parametrize("blank", BLANKS)
def test_invisible_twin_and_only_id_refused(blank):
    with pytest.raises(ValueError):
        Migration("001.cypher" + blank, "abc123", ["CREATE (n)"])
    with pytest.raises(ValueError):
        Migration(blank + "001.cypher", "abc123", ["CREATE (n)"])
    with pytest.raises(ValueError):
        Migration(blank, "abc123", ["CREATE (n)"])


@pytest.mark.parametrize("blank", BLANKS)
def test_invisible_twin_and_only_checksum_refused(blank):
    with pytest.raises(ValueError):
        Migration("001.cypher", "abc123" + blank, ["CREATE (n)"])
    with pytest.raises(ValueError):
        Migration("001.cypher", blank, ["CREATE (n)"])


def test_combining_only_id_and_checksum_refused():
    with pytest.raises(ValueError):
        Migration("\u0301", "abc123", ["CREATE (n)"])
    with pytest.raises(ValueError):
        Migration("001.cypher", "\u0301", ["CREATE (n)"])


@pytest.mark.parametrize("blank", BLANKS)
def test_ledger_invisible_twin_never_reruns(blank):
    # Ledger already applied the invisible twin; the honest file must
    # not silently claim fresh and re-run every statement.
    d = _Driver(ledger=[{"id": "001.cypher" + blank, "checksum": "abc123",
                         "status": "applied", "applied_at": None}])
    mig = Migration("001.cypher", "abc123", ["CREATE (n)"])
    with pytest.raises(RuntimeError, match="malformed migration ledger"):
        asyncio.run(apply_migrations(_g(d), migrations=[mig]))
    assert "CREATE (n)" not in d.calls


@pytest.mark.parametrize("field", ["checksum", "status"])
def test_ledger_invisible_field_malformed(field):
    row = {"id": "001.cypher", "checksum": "abc123",
           "status": "applied", "applied_at": None}
    row[field] = row[field] + "\u2800"
    with pytest.raises(RuntimeError, match="malformed"):
        asyncio.run(applied_migrations(_g(_Driver(ledger=[row]))))


def test_honest_migration_still_applies():
    for mid in ["001.cypher", "001_café.cypher", "🚀.cypher"]:
        assert Migration(mid, "abc123", ["CREATE (n)"]).migration_id == mid
    d = _Driver()
    mig = Migration("001.cypher", "abc123", ["CREATE (n)"])
    result = asyncio.run(apply_migrations(_g(d), migrations=[mig]))
    assert result == {"applied": 1, "skipped": 0, "total": 1,
                      "unknown_applied": []}
    assert "CREATE (n)" in d.calls
