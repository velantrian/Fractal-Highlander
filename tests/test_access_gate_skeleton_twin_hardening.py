"""Visual-twin ids inside one access_gate audience/packet (2026-12-16).

Recipients "l1"+"I1", "O0"+"00", Latin "a"+Cyrillic "а" or
"Wife"+"wife" attested two visually identical people; fact_ids
"l1"+"I1" rendered two identical packet headers, and allowed "l1"
beside denied "I1" read as one fact both shown and withheld.
Matching stays exact: a twin requester is denied, never folded in.
"""
import pytest

from core.access_gate import (AccessRequest, MemoryFact, gate_facts,
                              recipient_allowed, validate_people)


@pytest.mark.parametrize("pair", [
    ("l1", "I1"), ("l1", "11"), ("O0", "00"), ("o1", "01"),
    ("a", "а"), ("e1", "е1"), ("Wife", "wife"),
    ("і1", "11"), ("ο0", "00"),
])
def test_recipient_twins_refused(pair):
    with pytest.raises(ValueError):
        MemoryFact("f1", "owner", "secret text", pair, ("owner",))
    with pytest.raises(ValueError):
        validate_people(pair)


def test_observed_by_twins_refused():
    with pytest.raises(ValueError):
        MemoryFact("f1", "owner", "secret text", (), ("l1", "I1"))


def test_packet_fact_id_twins_refused():
    f1 = MemoryFact("l1", "owner", "first secret", ("wife",), ("owner",))
    f2 = MemoryFact("I1", "owner", "second secret", ("wife",), ("owner",))
    with pytest.raises(ValueError):
        gate_facts((f1, f2), AccessRequest("owner", "wife"))


def test_allowed_denied_twin_overlap_refused():
    f1 = MemoryFact("l1", "owner", "first secret", ("wife",), ("owner",))
    f2 = MemoryFact("I1", "owner", "second secret", ("husband",),
                    ("owner",))
    with pytest.raises(ValueError):
        gate_facts((f1, f2), AccessRequest("owner", "wife"))


def test_honest_distinct_and_single_twin_still_work():
    fact = MemoryFact("f1", "owner", "secret text",
                      ("wife", "husband", "S5", "55"), ("owner",))
    assert fact.allowed_recipients == ("wife", "husband", "S5", "55")
    # A lone twin-shaped id is valid; only its twin beside it is not.
    assert recipient_allowed("owner", "I1", ("I1",), ("owner",)) is True
    # Matching is exact: the visual twin does not inherit access.
    assert recipient_allowed("owner", "l1", ("I1",), ("owner",)) is False
