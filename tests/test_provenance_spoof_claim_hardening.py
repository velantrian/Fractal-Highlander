"""Spoofed __class__ claim hardening: core/provenance._sources.

The bare/subclass arms failed closed on claim=str/list/dict, but a
claim outside those types (int/object/float/bool) fell through to the
generic-stream arm, whose inventing __iter__ attested forged source
ids and minted a provenance id over them (2026-12-17 probe: 5/17
holes). Generic streams must now claim their real type; honest
containers, generators and custom iterables are unchanged.
"""

import pytest

from core.provenance import build_provenance_record, provenance_id

SECRET = "SECRET-XYZ"


def _inventing(claim):
    class Inventing:
        @property
        def __class__(self):
            return claim

        def __iter__(self):
            return iter(["ep:forged-1", "ep:forged-2"])

    return Inventing()


def _raising(exc):
    class Hostile:
        @property
        def __class__(self):
            raise exc

        def __iter__(self):
            return iter(["ep:forged-1"])

    return Hostile()


@pytest.mark.parametrize(
    "claim", [int, object, float, bool, bytes, dict, str, list, tuple, set])
def test_spoofed_claim_inventing_iter_refused(claim):
    with pytest.raises(TypeError):
        provenance_id(kind="derived", source_ids=_inventing(claim),
                      activity="synthesis")


@pytest.mark.parametrize(
    "exc", [RuntimeError(SECRET), KeyboardInterrupt(SECRET),
            SystemExit(SECRET)])
def test_raising_claim_inventing_iter_refused_clean(exc):
    with pytest.raises(TypeError) as err:
        provenance_id(kind="derived", source_ids=_raising(exc),
                      activity="synthesis")
    assert SECRET not in str(err.value)


def test_build_record_spoofed_claim_refused():
    with pytest.raises(TypeError):
        build_provenance_record(kind="derived", source_ids=_inventing(int),
                                activity="synthesis", agent="velan")


def test_honest_containers_and_streams_unchanged():
    expected = provenance_id(kind="derived", source_ids=["ep:1", "ep:2"],
                             activity="synthesis")
    assert provenance_id(kind="derived", source_ids=("ep:2", "ep:1"),
                         activity="synthesis") == expected
    assert provenance_id(kind="derived",
                         source_ids=(x for x in ["ep:1", "ep:2"]),
                         activity="synthesis") == expected

    class HonestIterable:
        def __iter__(self):
            return iter(["ep:1", "ep:2"])

    assert provenance_id(kind="derived", source_ids=HonestIterable(),
                         activity="synthesis") == expected
