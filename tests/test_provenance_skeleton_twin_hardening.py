"""Visual-twin source ids in core.provenance (2026-12-16 probe).

source_ids ["l1", "I1"], ["O0", "00"], Latin "ace" beside Cyrillic
"асе" and ["Source1", "source1"] attested one source twice as
independent evidence; provenance_persistence already refused the
same list, so this layer minted provenance that could never be
stored honestly. Within-id guards cannot see across ids. Exact
repeats keep deduping; distinct twin spellings are refused.
"""
import pytest

from core.provenance import build_provenance_record, provenance_id

CYR_ACE = "асе"  # renders as Latin ace
CYR_VE = "В"  # renders as Latin B
BASE = dict(kind="derived", activity="synthesis", agent="velan")


@pytest.mark.parametrize("source_ids", [
    ["l1", "I1"], ["I1", "l1"], ["O0", "00"], ["o1", "01"],
    ["ace", CYR_ACE], [CYR_VE + "1", "B1"],
    ["Source1", "source1"], ["і", "i"],  # Cyrillic і
    ["ep-1", "l1", "I1"],  # twin hidden among honest ids
])
def test_twin_source_ids_refused(source_ids):
    with pytest.raises(ValueError, match="twin spellings"):
        provenance_id(source_ids=source_ids, **BASE)
    with pytest.raises(ValueError, match="twin spellings"):
        build_provenance_record(source_ids=source_ids, **BASE)


def test_exact_repeats_still_dedupe():
    record = build_provenance_record(
        source_ids=["ep:1", "ep:1"], **BASE)
    assert record["source_ids"] == ["ep:1"]


def test_honest_distinct_sources_stay_verbatim():
    source_ids = ["o1", "x1", "S5", "Z2", "B8", "rn1", "m1", "café"]
    record = build_provenance_record(source_ids=source_ids, **BASE)
    assert record["source_ids"] == sorted(source_ids)


def test_single_twin_shaped_source_stays_valid():
    for source_id in ("l1", "O0", CYR_ACE):
        record = build_provenance_record(source_ids=[source_id], **BASE)
        assert record["source_ids"] == [source_id]


def test_legacy_id_unchanged_for_honest_sources():
    # Id minted before the twin check (probe 2026-12-16): honest
    # source lists keep their canonical id byte for byte.
    assert provenance_id(
        kind="derived", source_ids=["l1"], activity="synthesis",
    ).startswith("prov:derived:0d75f171511")
