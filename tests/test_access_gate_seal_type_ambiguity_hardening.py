"""gate_metadata_seal must seal people, not arbitrary iterables.

Probed 2026-12-16: seal("wife", ()) == seal(("w", "i", "f", "e"), ())
because list("wife") splits into characters, a dict sealed as its
keys, bytes as ints, and nested/int/None "ids" sealed happily.
gate_metadata_intact then blessed the character audience and even a
forbidden path-shaped id ("a/b") as intact. The seal is the tamper
evidence for recipient metadata, so its input must be validated as
people (exact tuple/list of plain ids) at the root, and intact must
refuse audiences that could never have been sealed honestly.
permission_f1 likewise counted truthy strings/ints as disclosures;
only exact bool pairs in a bounded list/tuple are a measurement.
"""
import pytest

from core.access_gate import (gate_metadata_intact, gate_metadata_seal,
                              permission_f1)


def test_honest_seal_round_trips_and_list_canonicalises():
    seal = gate_metadata_seal(("wife", "travel_agent"), ("velan",))
    assert gate_metadata_intact(seal, ("wife", "travel_agent"), ("velan",))
    assert gate_metadata_seal(["wife"], []) == gate_metadata_seal(("wife",), ())
    assert not gate_metadata_intact(seal, ("wife",), ("velan",))


@pytest.mark.parametrize("bad", [
    "wife",                 # string splits into character recipients
    {"wife": 1},            # dict seals as its keys
    b"ab",                  # bytes seal as ints
    (97, 98),
    (123, None, ["x"]),
    None,
    42,
    ("a/b",),               # forbidden path-shaped id
    ("wife", "wife"),       # duplicates
    (" wife",),             # padded twin
])
def test_seal_refuses_non_people(bad):
    with pytest.raises(ValueError):
        gate_metadata_seal(bad, ())
    with pytest.raises(ValueError):
        gate_metadata_seal((), bad)


def test_intact_refuses_audiences_never_sealable():
    # A seal forged over raw JSON of invalid ids must not attest.
    import hashlib
    import json
    raw = json.dumps([["a/b"], []], ensure_ascii=False, separators=(",", ":"))
    forged = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    assert not gate_metadata_intact(forged, ("a/b",), ())
    assert not gate_metadata_intact(gate_metadata_seal(("wife",), ()),
                                    "wife", ())
    assert not gate_metadata_intact(None, ("wife",), ())
    assert not gate_metadata_intact(123, ("wife",), ())


def test_permission_f1_exact_bools_only():
    assert permission_f1([(True, True), (False, False)]) == 1.0
    assert permission_f1([]) == 0.0
    for bad in ([(1, 1), (0, 0)],
                [("allow", "yes"), ("deny", "")],
                [(True, "False"), (False, "False")],
                [(True, None), (False, False)],
                "not-pairs",
                None,
                [(True, True)] * 100_001):
        with pytest.raises(ValueError):
            permission_f1(bad)
