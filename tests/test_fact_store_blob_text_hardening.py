"""BLOB stored text must fail closed as ValueError (2026-12-17 probe).

SQLite TEXT affinity converts numbers but never BLOBs, so a tampered
row can hold bytes in the text column. records() fed those bytes to
_fact_text, which iterated ints into unicodedata.category and died
with a raw TypeError instead of the promised fail-closed ValueError.
The audience columns already refused non-text; text now does too.
Blob fact_id / audience controls pin the neighbouring refusals.
"""
import sqlite3

import pytest

from core.fact_store import FactStore


def _tampered(tmp_path, column, payload):
    db = tmp_path / "facts.db"
    store = FactStore(db)
    store.write_fact("velan", "secret diary", fact_id="F1")
    store.close()
    conn = sqlite3.connect(db)
    conn.execute(f"UPDATE facts SET {column}=?", (payload,))
    conn.commit()
    conn.close()
    return db


@pytest.mark.parametrize("payload", [
    sqlite3.Binary(b"\xff\xfe secret"),
    sqlite3.Binary(b"plain ascii bytes"),
    sqlite3.Binary(b""),
])
def test_blob_text_fails_closed_value_error(tmp_path, payload):
    db = _tampered(tmp_path, "text", payload)
    with pytest.raises(ValueError, match="stored text is not text"):
        FactStore(db).records("velan")


@pytest.mark.parametrize("column", ["fact_id", "allowed_recipients",
                                    "observed_by"])
def test_blob_neighbour_columns_stay_value_error(tmp_path, column):
    db = _tampered(tmp_path, column, sqlite3.Binary(b"F1"))
    with pytest.raises(ValueError):
        FactStore(db).records("velan")


def test_honest_text_still_reads(tmp_path):
    db = tmp_path / "facts.db"
    store = FactStore(db)
    store.write_fact("velan", "secret diary", fact_id="F1")
    records = store.records("velan")
    assert len(records) == 1
    store.close()
