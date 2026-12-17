"""migrations Mc-virama / visible-base hardening (2026-12-16 cycle).

Spacing combining viramas / musical stems (category Mc) render as
nothing yet were not in the invisible set: "001.cypher" + virama
ledger-matched as a different migration from "001.cypher", so its
statements re-ran; the same glyph twinned checksum and ledger status.
A bare currency symbol ("$"/"€", Sc) attested a phantom id/checksum,
and a punctuation-only statement ("...") passed validation, took the
'applying' claim, then failed at the driver, poisoning the ledger
into partial-unknown.
"""
import asyncio
from types import SimpleNamespace

import pytest

from core.migrations import Migration, applied_migrations

VIRAMAS = [
    "\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
    "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d",
]


class _Driver:
    def __init__(self, ledger):
        self.ledger = ledger

    async def execute_query(self, query, **kw):
        return SimpleNamespace(records=self.ledger)


@pytest.mark.parametrize("virama", VIRAMAS)
def test_mc_virama_twin_id_refused(virama):
    with pytest.raises(ValueError):
        Migration("001.cypher" + virama, "abc123", ["CREATE (n)"])
    with pytest.raises(ValueError):
        Migration(virama + "001.cypher", "abc123", ["CREATE (n)"])
    with pytest.raises(ValueError):
        Migration(virama, "abc123", ["CREATE (n)"])


@pytest.mark.parametrize("virama", VIRAMAS)
def test_mc_virama_twin_checksum_refused(virama):
    with pytest.raises(ValueError):
        Migration("001.cypher", "abc123" + virama, ["CREATE (n)"])
    with pytest.raises(ValueError):
        Migration("001.cypher", virama, ["CREATE (n)"])


@pytest.mark.parametrize("virama", VIRAMAS)
def test_mc_virama_ledger_status_and_checksum_refused(virama):
    for row in (
        {"id": "001.cypher", "checksum": "abc123",
         "status": "applied" + virama, "applied_at": None},
        {"id": "001.cypher", "checksum": "abc123" + virama,
         "status": "applied", "applied_at": None},
        {"id": "001.cypher" + virama, "checksum": "abc123",
         "status": "applied", "applied_at": None},
    ):
        with pytest.raises(RuntimeError):
            asyncio.run(applied_migrations(
                SimpleNamespace(driver=_Driver([row]))))


@pytest.mark.parametrize("phantom", ["$", "€", "£", "...", "---", "_"])
def test_phantom_id_and_checksum_refused(phantom):
    with pytest.raises(ValueError):
        Migration(phantom, "abc123", ["CREATE (n)"])
    with pytest.raises(ValueError):
        Migration("001.cypher", phantom, ["CREATE (n)"])


@pytest.mark.parametrize("phantom", ["...", "$", "---", "_", "€"])
def test_phantom_statement_refused_before_claim(phantom):
    with pytest.raises(ValueError):
        Migration("001.cypher", "abc123", [phantom])
    with pytest.raises(ValueError):
        Migration("001.cypher", "abc123", ["CREATE (n)", phantom])


def test_legit_values_kept():
    # Visible Mc (Devanagari vowel sign), accented Latin, currency with
    # digits, sun symbol and ordinary Cypher stay legal.
    Migration("001-\u0915\u093e.cypher", "abc123", ["CREATE (n)"])
    Migration("001-caf\u00e9.cypher", "$100", ["RETURN $param"])
    Migration("\u2600.cypher", "deadbeef", ["CREATE (n {name: 'Велан'})"])
    m = Migration("001.cypher", "abc123", ["CREATE (n)"])
    assert m.migration_id == "001.cypher"
