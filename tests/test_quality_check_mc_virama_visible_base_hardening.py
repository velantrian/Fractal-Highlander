"""quality_check: Mc-virama invisible twins + punctuation phantoms.

"Person" + U+A9C0 (Mc virama, renders as nothing) minted a parallel
breakdown type beside the honest one, and punctuation/currency-only
labels ("...", "$") attested phantom node types.
"""
import pytest

from queries.quality_check import _clean_label, summarize_graph_quality

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]


@pytest.mark.parametrize("virama", VIRAMAS)
def test_mc_virama_twin_label_refused(virama):
    assert _clean_label("Person" + virama) is None


@pytest.mark.parametrize("label", ["...", "---", "$", "_", "-", "=", "%", "///"])
def test_punctuation_only_label_is_phantom(label):
    assert _clean_label(label) is None


@pytest.mark.parametrize("label", ["Person", "café", "Велан", "$100", "42",
                                   "☀", "😀", "का", "Personा"])
def test_honest_labels_kept(label):
    assert _clean_label(label) == label


def test_summary_counts_twins_and_phantoms_malformed():
    summary = summarize_graph_quality(
        [{"labels": ["Person"], "cnt": 2},
         {"labels": ["Person\ua9c0"], "cnt": 3},
         {"labels": ["..."], "cnt": 5}],
        [{"cnt": 1}],
    )
    assert summary["node_breakdown"] == {"Person": 2}
    assert summary["total_nodes"] == 2
    assert summary["malformed_records"] == 2
