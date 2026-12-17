"""Late-writes event-id skeleton twins: one visible event, one attestation.

Probed 2026-12-16: _event_ids deduped exactly only, so a driver row
attested "l1"+"I1", "O0"+"00", Latin "ace"+Cyrillic "асе" (etc.) as two
reopened erasures rendering as one event. Distinct twin spellings now
refuse fail-closed; exact repeats still dedupe, S/5 and Z/2 stay
distinct, a singleton twin-shaped id stays valid.
"""

import pytest

from core.late_writes import _event_ids

TWINS = [
    ("l1", "I1"), ("O0", "00"), ("ace", "асе"), ("log1", "logl"),
    ("data_o", "data_0"), ("B1", "В1"), ("H1", "Η1"),
    ("Velan", "velan"), ("e1", "е1"),
]


@pytest.mark.parametrize("a,b", TWINS)
def test_twin_event_ids_refused(a, b):
    with pytest.raises(ValueError):
        _event_ids([a, b])
    with pytest.raises(ValueError):
        _event_ids([b, a])


@pytest.mark.parametrize("ids", [
    ["s5", "55"], ["z2", "22"], ["b8", "88"], ["burn", "bum"],
    ["abc", "abd"], ["l1"], ["ace"], ["abc", "abc"], [],
])
def test_honest_event_ids_unchanged(ids):
    assert _event_ids(ids) == list(dict.fromkeys(ids))
