"""Separator/dot twins in provenance, identity and instance owner ids.

The canonical registries in core.text_utils already refuse dash/
underscore/apostrophe and dot look-alikes for config group ids, but
provenance agent/activity/source, identity labels/uuid and the
instance owner env never imported them: "velan"+U+2010+"x" minted a
parallel provenance/owner beside "velan-x", and "ep"+U+00B7+"1" a
parallel source beside "ep.1" (probed 2026-12-16). person_name also
accepted ASCII brackets/slashes that forge "[id]" headers, and
provenance re-validated every duplicate source id from scratch
(20k duplicates of a 512-char id: ~7.4s CPU).
"""
import os

import pytest

from core.identity import _clean_label, _validated_link_facts
from core.instance import get_instance_user_id
from core.provenance import build_provenance_record, provenance_id
from core.text_utils import (
    IDENTIFIER_DOT_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    has_identifier_dot_lookalike,
)

SEP = sorted(IDENTIFIER_SEPARATOR_LOOKALIKES)
# Dot glyphs that are twins in a Latin context (native-context glyphs
# are refused between Latin neighbours by the predicate itself).
DOT = [g for g in sorted(IDENTIFIER_DOT_LOOKALIKES)
       if has_identifier_dot_lookalike(f"ep{g}1")]


@pytest.mark.parametrize("glyph", SEP)
def test_provenance_separator_twins_refused(glyph):
    base = dict(kind="k", source_ids=["ep:1"], activity="act", agent="velan")
    for field in ("agent", "activity"):
        with pytest.raises(ValueError):
            provenance_id(**{**base, field: f"velan{glyph}x"})
    with pytest.raises(ValueError):
        provenance_id(**{**base, "source_ids": [f"ep{glyph}1"]})


@pytest.mark.parametrize("glyph", DOT)
def test_provenance_dot_twins_refused(glyph):
    base = dict(kind="k", source_ids=["ep:1"], activity="act", agent="velan")
    for field in ("agent", "activity"):
        with pytest.raises(ValueError):
            provenance_id(**{**base, field: f"velan{glyph}x"})
    with pytest.raises(ValueError):
        provenance_id(**{**base, "source_ids": [f"ep{glyph}1"]})


# Identity NFKC-canonicalises first, so glyphs folding onto the honest
# ASCII separator land on the same identity (not a parallel twin);
# the rest must refuse.
import unicodedata as _ud
IDENTITY_TWINS = [g for g in SEP + DOT
                  if _ud.normalize("NFKC", f"velan{g}x") == f"velan{g}x"]


@pytest.mark.parametrize("glyph", IDENTITY_TWINS)
def test_identity_separator_dot_twins_refused(glyph):
    for field in ("user_id", "group_id", "person_name"):
        with pytest.raises(ValueError):
            _clean_label(f"velan{glyph}x", field)
    result = type("R", (), {"records": [
        {"other_users": 0, "other_persons": 0,
         "uuid": f"abc{glyph}def"}]})()
    with pytest.raises(LookupError):
        _validated_link_facts(result)


@pytest.mark.parametrize("glyph", SEP + DOT)
def test_instance_separator_dot_twins_refused(glyph, monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", f"velan{glyph}x")
    with pytest.raises(RuntimeError):
        get_instance_user_id()


@pytest.mark.parametrize("bad", ["[velan]", "velan/x", "velan\\x",
                                 "velan] [x"])
def test_person_name_brackets_slashes_refused(bad):
    with pytest.raises(ValueError):
        _clean_label(bad, "person_name")


def test_honest_separators_stay_legal(monkeypatch):
    pid = provenance_id(kind="k", source_ids=["ep.1", "ep-1", "ep_1"],
                        activity="re-synthesis", agent="velan-x")
    assert pid.startswith("prov:k:")
    assert _clean_label("Anne-Marie O'Neil", "person_name") == \
        "Anne-Marie O'Neil"
    assert _clean_label("velan-x_1.y", "user_id") == "velan-x_1.y"
    # Catalan ela geminada is orthography, not a dot twin.
    assert _clean_label("paral·lel", "person_name") == "paral·lel"
    monkeypatch.setenv("FRACTAL_USER_ID", "velan-x_1.y")
    assert get_instance_user_id() == "velan-x_1.y"


def test_duplicate_sources_dedupe_and_record_consistent():
    rec = build_provenance_record(
        kind="k", source_ids=["e" * 512] * 5000 + ["ep:1"],
        activity="act", agent="velan", payload="x")
    assert rec["source_ids"] == ["e" * 512, "ep:1"]
    assert rec["provenance_id"] == provenance_id(
        kind="k", source_ids=["ep:1", "e" * 512], activity="act",
        agent="velan", payload_digest=rec["payload_sha256"])
