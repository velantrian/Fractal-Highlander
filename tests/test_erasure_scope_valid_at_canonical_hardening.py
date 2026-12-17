"""Seed valid_at is compared lexicographically in Cypher
(toString(e.valid_at) >= $va) to bound the exposed window, but
_valid_at returned the raw spelling after a fromisoformat parse.
Basic ("20261216") and week ("2026-W51-3") spellings sort after every
extended "2026-12-..." timestamp, so the exposed window silently
emptied and an incomplete area published as complete. A space
separator, a Z suffix and a non-UTC offset likewise sort differently
from the moment they state, and a 7+-digit fraction was silently
truncated. The seed moment must be canonicalised to UTC ISO (the
spelling stored timestamps sort by) or refused.
"""
import pytest

from core import erasure_scope as es


@pytest.mark.parametrize("value,expected", [
    # basic / week spellings of the same day
    ("20261216", "2026-12-16T00:00:00+00:00"),
    ("2026-W51-3", "2026-12-16T00:00:00+00:00"),
    ("2026W513", "2026-12-16T00:00:00+00:00"),
    ("20261216T080000+00:00", "2026-12-16T08:00:00+00:00"),
    # space separator / Z suffix / lowercase t,z
    ("2026-12-16 08:00:00+00:00", "2026-12-16T08:00:00+00:00"),
    ("2026-12-16T08:00:00Z", "2026-12-16T08:00:00+00:00"),
    ("2026-12-16t08:00:00z", "2026-12-16T08:00:00+00:00"),
    # non-UTC offset states a different lexicographic position
    ("2026-12-16T10:00:00+01:00", "2026-12-16T09:00:00+00:00"),
    ("2026-12-16T01:00:00+05:00", "2026-12-15T20:00:00+00:00"),
    # honest canonical spellings survive unchanged in meaning
    ("2026-12-16", "2026-12-16T00:00:00+00:00"),
    ("2026-12-16T08:00:00+00:00", "2026-12-16T08:00:00+00:00"),
    ("2026-12-16T08:00:00.500000+00:00", "2026-12-16T08:00:00.500000+00:00"),
])
def test_valid_at_canonicalised_to_utc(value, expected):
    assert es._valid_at(value) == expected
    seed = es._seed({"target_uuid": "t", "group_id": "g", "valid_at": value})
    assert seed.valid_at == expected


def test_empty_valid_at_stays_unknown():
    assert es._valid_at("") == ""


@pytest.mark.parametrize("value", [
    "2026-12-16T08:00:00.1234567+00:00",   # overprecise fraction truncated before
    " 2026-12-16T08:00:00+00:00",          # padded twin
    "2026-12-16T08:00:00+00:00 ",
    "2026-W51",                             # week without weekday invents Monday
    "2026-12-16X08:00:00",                  # garbage separator
    "２０２６-12-16",                        # non-ASCII digits
    "not-a-date",
    "9999-99-99",
])
def test_valid_at_garbage_refused(value):
    with pytest.raises(ValueError):
        es._valid_at(value)
