"""safe_graphiti boundary hardening (2026-12-15 cycle).

Probes confirmed: str subclass strip()/slice forged a clean uuid and
summary, dict subclass get() forged fields, Zl/Zp passed in labels,
NUL/ESC/CR passed in summary, NFC/NFD twins deduped as two truths,
mixed-script homoglyph uuid and internal-space uuid passed, and an
oversized/raising container reported dropped=0 beside errored=1
(caller's invalid = dropped - errored went negative).
"""
from types import SimpleNamespace as NS

from core.safe_graphiti import filter_graphiti_results, safe_edge, safe_entity


class _EvilStrip(str):
    def strip(self, *a):
        return "u1"


class _EvilSlice(str):
    def __getitem__(self, key):
        return "clean summary"


class _EvilDict(dict):
    def get(self, key, default=None):
        return {"uuid": "u9", "name": "Forged"}.get(key, default)


def test_str_subclass_cannot_forge_identity_or_text():
    assert safe_entity({"uuid": _EvilStrip("BAD\nX"), "name": "A"}) is None
    out = safe_entity(
        {"uuid": "u", "name": "A", "summary": _EvilSlice("x\x1b[31mRED")}
    )
    assert out["summary"] == "x[31mRED"  # real chars, ESC dropped


def test_dict_subclass_get_cannot_forge_fields():
    out = safe_entity(_EvilDict(uuid="real", name="Real"))
    assert out["uuid"] == "real" and out["name"] == "Real"


def test_zl_zp_refused_in_labels_newline_in_text():
    assert safe_entity({"uuid": "u\u2028FAKE", "name": "A"}) is None
    assert safe_entity({"uuid": "u", "name": "A\u2029B"}) is None
    out = safe_entity({"uuid": "u", "name": "A", "summary": "a\u2028b"})
    assert out["summary"] == "a\nb"


def test_controls_dropped_from_free_text_newline_tab_kept():
    out = safe_entity(
        {"uuid": "u", "name": "A", "summary": "a\x00b\x1b[2Jc\rd\ne\tf"}
    )
    assert out["summary"] == "ab[2Jcd\ne\tf"
    edge = safe_edge(
        {"source_node_uuid": "a", "target_node_uuid": "b",
         "relationship_type": "R", "fact": "x\x07y"}
    )
    assert edge["fact"] == "xy"


def test_nfc_composition_unifies_twins():
    assert safe_entity({"uuid": "u", "name": "Cafe\u0301"})["name"] == "Caf\u00e9"
    out = filter_graphiti_results(NS(
        extracted_entities=[],
        extracted_edges=[
            {"source_node_uuid": "a", "target_node_uuid": "b",
             "relationship_type": "caf\u00e9", "fact": "f"},
            {"source_node_uuid": "a", "target_node_uuid": "b",
             "relationship_type": "cafe\u0301", "fact": "f"},
        ],
    ))
    assert len(out["edges"]) == 1 and out["dropped_edges"] == 1


def test_identifier_homoglyph_and_internal_space_refused_name_kept():
    assert safe_entity({"uuid": "pr\u043eject", "name": "A"}) is None
    assert safe_entity({"uuid": "u 1", "name": "A"}) is None
    # Human names may mix scripts and spaces.
    out = safe_entity({"uuid": "u", "name": "Project \u041f\u0440\u043e\u0435\u043a\u0442"})
    assert out is not None


def test_oversized_container_dropped_lower_bound_honest():
    big = NS(
        extracted_entities=[{"uuid": str(i), "name": "N"} for i in range(10_001)],
        extracted_edges=[],
    )
    out = filter_graphiti_results(big)
    assert out["status"] == "DEGRADED_ERROR"
    assert out["errored_entities"] == 1
    assert out["dropped_entities"] >= 10_001
    assert out["dropped_entities"] - out["errored_entities"] >= 0


def test_raising_generator_counts_undelivered():
    def gen():
        yield {"uuid": "u1", "name": "A"}
        raise RuntimeError("boom")

    out = filter_graphiti_results(NS(extracted_entities=gen(), extracted_edges=[]))
    assert out["status"] == "DEGRADED_ERROR"
    assert out["entities"] == []
    assert out["dropped_entities"] >= 2
    assert out["dropped_entities"] - out["errored_entities"] >= 0


def test_huge_padding_label_refused_fast():
    assert safe_entity({"uuid": " " * 100_000 + "u", "name": "A"}) is None
    assert safe_entity({"uuid": " u ", "name": "A"})["uuid"] == "u"
