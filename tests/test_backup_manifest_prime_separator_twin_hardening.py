"""Prime/quote/comma/underscore/pipe restore twins in backup paths.

The collision fold mapped every IDENTIFIER_SEPARATOR_LOOKALIKES glyph
onto "-", but the honest ASCII glyphs those twins render as -- "'",
'"', ",", "_" -- were never folded into the same bucket, so
"a'b.txt" beside "a\\u2032b.txt" (prime), 'a"b.txt' beside
"a\\u201cb.txt", "a,b.txt" beside "a\\u201ab.txt" and "a_b.txt" beside
"a\\u02cdb.txt" inventoried and verified full as two visually
identical backup files (probe 2026-12-16, the open
"backup_manifest prime twin" item). Pipe/backslash twins were not
folded at all: "a|b.txt" beside "a\\u00a6b.txt" and "a/b.txt" beside
"a\\u2216b.txt" also verified full. The fold now maps each separator
twin onto the honest glyph it renders as (double/triple primes onto
two/three apostrophes), pipe twins onto "|" and backslash twins
onto the separator; honest "-" vs "_" vs "'" vs "," stay distinct
and a singleton twin-shaped name still inventories.
"""
import pytest

from core.backup_manifest import (_fold_path, inventory, verify_manifest,
                                  write_manifest)

TWINS = [
    ("a'b.txt", "a\u2032b.txt"),    # prime vs apostrophe
    ("a'b.txt", "a\u2019b.txt"),    # right single quote
    ("a'b.txt", "a\u2018b.txt"),    # left single quote
    ("a'b.txt", "a\u02bcb.txt"),    # modifier apostrophe
    ("a'b.txt", "a\u02b9b.txt"),    # modifier prime
    ("a'b.txt", "a\uff07b.txt"),    # fullwidth apostrophe
    ("a'b.txt", "a\u2035b.txt"),    # reversed prime
    ("a''b.txt", "a\u2033b.txt"),   # double prime = two apostrophes
    ("a''b.txt", "a\u2036b.txt"),   # reversed double prime
    ("a'''b.txt", "a\u2034b.txt"),  # triple prime
    ("a'''b.txt", "a\u2037b.txt"),  # reversed triple prime
    ('a"b.txt', "a\u201cb.txt"),    # left double quote
    ('a"b.txt', "a\u201db.txt"),    # right double quote
    ('a"b.txt', "a\u201fb.txt"),    # double high-reversed-9 quote
    ("a,b.txt", "a\u201ab.txt"),    # single low-9 quote = comma shape
    ("a,b.txt", "a\u201eb.txt"),    # double low-9 quote
    ("a'b.txt", "a\u201bb.txt"),    # single high-reversed-9 quote
    ("a_b.txt", "a\u02cdb.txt"),    # low macron vs underscore
    ("a_b.txt", "a\u2017b.txt"),    # double low line
    ("a_b.txt", "a\u203fb.txt"),    # undertie
    ("a_b.txt", "a\uff3fb.txt"),    # fullwidth low line
    ("a-b.txt", "a\u2010b.txt"),    # hyphen twin vs dash (already held)
    ("a|b.txt", "a\u00a6b.txt"),    # broken bar vs pipe
    ("a|b.txt", "a\u2758b.txt"),    # light vertical bar
    ("a|b.txt", "a\u2016b.txt"),    # double vertical line
    ("a/b.txt", "a\u2216b.txt"),    # set minus vs separator
    ("a/b.txt", "a\u2223b.txt"),    # divides vs separator
]

DISTINCT = [
    ("a-b.txt", "a_b.txt"),
    ("a'b.txt", "a-b.txt"),
    ("a,b.txt", "a-b.txt"),
    ("a'b.txt", "ab.txt"),
    ("o'brien.txt", "obrien.txt"),
    ("a,b.txt", "ab.txt"),
    ("a_b.txt", "ab.txt"),
]


@pytest.mark.parametrize("a,b", TWINS)
def test_prime_separator_twin_paths_collide(a, b):
    assert _fold_path(a) == _fold_path(b)


@pytest.mark.parametrize("a,b", TWINS[:6] + TWINS[21:])
def test_prime_separator_twin_paths_are_refused(tmp_path, a, b):
    for rel in (a, b):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="collide"):
        inventory(tmp_path)


@pytest.mark.parametrize("a,b", DISTINCT)
def test_honest_separators_stay_distinct(a, b):
    assert _fold_path(a) != _fold_path(b)


def test_singleton_prime_shaped_name_still_inventories(tmp_path):
    for rel in ("don\u2019t.txt", "a\u2032b.txt", "c\u201cd.txt",
                "e_f.txt", "g-h.txt"):
        (tmp_path / rel).write_bytes(b"only")
    write_manifest(tmp_path)
    result = verify_manifest(tmp_path)
    assert result["status"] == "HASHES_VERIFIED"
    assert result["attestation_level"] == "full"
    assert result["warnings"] == []
