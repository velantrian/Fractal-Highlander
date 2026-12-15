"""quality_check subclass forgery: forged labels/counts, twins, overflow."""
from queries.quality_check import MAX_COUNT, summarize_graph_quality as summarize


class EvilStr(str):
    def strip(self, *args):
        return "Person"


class EvilList(list):
    def __getitem__(self, index):
        return "Forged"

    def __len__(self):
        return 1


class LyingDict(dict):
    def __getitem__(self, key):
        return {"labels": ["Real"], "cnt": 7}[key]

    def get(self, key, default=None):
        return {"labels": ["Real"], "cnt": 7}.get(key, default)


def test_str_subclass_label_cannot_forge_breakdown_key():
    summary = summarize([{"labels": [EvilStr("Secret")], "cnt": 3}], [])
    assert summary["node_breakdown"] == {"Secret": 3}
    assert summary["malformed_records"] == 0


def test_list_subclass_labels_and_records_are_malformed():
    summary = summarize([{"labels": EvilList(["Real"]), "cnt": 3}], [])
    assert summary["total_nodes"] == 0
    assert summary["malformed_records"] == 1

    class EvilRecords(list):
        def __len__(self):
            return 1

        def __getitem__(self, index):
            return [{"labels": ["Forged"], "cnt": 99}]

    summary = summarize(EvilRecords([{"labels": ["Real"], "cnt": 1}]), [])
    assert summary["total_nodes"] == 0
    assert summary["malformed_records"] == 1


def test_dict_subclass_record_read_through_base_class():
    summary = summarize([LyingDict(labels=["X"], cnt=1)], [])
    assert summary["node_breakdown"] == {"X": 1}
    assert summary["total_nodes"] == 1


def test_raising_or_missing_record_fields_are_malformed_not_crash():
    class Raising:
        def get(self, key):
            raise RuntimeError("boom\nFAKE")

    summary = summarize([Raising(), {"cnt": 1}, {"labels": ["A"]}, None, 42],
                        [Raising(), {}])
    assert summary["total_nodes"] == 0
    assert summary["total_edges"] == 0
    assert summary["malformed_records"] == 7


def test_huge_padding_shell_label_refused_small_padding_ok():
    summary = summarize(
        [{"labels": [" " * 2_000_000 + "Person"], "cnt": 1},
         {"labels": ["  Person  "], "cnt": 2}], [])
    assert summary["node_breakdown"] == {"Person": 2}
    assert summary["malformed_records"] == 1


def test_unicode_twins_merge_or_are_refused():
    summary = summarize([
        {"labels": ["Cafe\u0301"], "cnt": 1},      # NFD
        {"labels": ["Caf\u00e9"], "cnt": 2},       # NFC twin
        {"labels": ["\uff30\uff45\uff52\uff53\uff4f\uff4e"], "cnt": 4},  # fullwidth
        {"labels": ["Person"], "cnt": 8},
        {"labels": ["A\u00a0B"], "cnt": 16},       # NBSP folds to space
        {"labels": ["A B"], "cnt": 32},
    ], [])
    assert summary["node_breakdown"] == {
        "A B": 48, "Caf\u00e9": 3, "Person": 12}
    assert summary["malformed_records"] == 0


def test_invisible_and_homoglyph_labels_refused():
    for label in ("A\u2028B", "A\u2029B", "Person\ufe0f",
                  "\u0410dmin", "bad\u0000label", "bad\ud800"):
        summary = summarize([{"labels": [label], "cnt": 1}], [])
        assert summary["total_nodes"] == 0, repr(label)
        assert summary["malformed_records"] == 1, repr(label)
    # Pure single-script labels stay valid.
    summary = summarize([{"labels": ["\u0427\u0435\u043b\u043e\u0432\u0435\u043a"],
                           "cnt": 1}], [])
    assert summary["total_nodes"] == 1


def test_dirty_second_label_and_label_cap_are_malformed():
    summary = summarize([
        {"labels": ["A", "bad\u202e"], "cnt": 1},
        {"labels": ["A"] * 65, "cnt": 1},
        {"labels": [], "cnt": 5},
    ], [])
    assert summary["node_breakdown"] == {"Unknown": 5}
    assert summary["malformed_records"] == 2


def test_aggregate_overflow_rows_are_malformed_not_summed():
    summary = summarize(
        [{"labels": ["A"], "cnt": MAX_COUNT},
         {"labels": ["A"], "cnt": 1},
         {"labels": ["B"], "cnt": 1}],
        [{"cnt": MAX_COUNT}, {"cnt": 1}])
    assert summary["total_nodes"] == MAX_COUNT
    assert summary["total_edges"] == MAX_COUNT
    assert summary["node_breakdown"] == {"A": MAX_COUNT}
    assert summary["malformed_records"] == 3
