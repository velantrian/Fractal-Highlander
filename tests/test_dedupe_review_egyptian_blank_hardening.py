"""Dedupe review must refuse Egyptian-blank / format-Mn twins.

Egyptian full/half blank (U+13441/U+13442, Lo) and the musical null
notehead (U+1D159, So) render as nothing, but dedupe_review.py's local
blank-glyph set lacked them (centre core.text_utils, identity,
instance, model_policy and migrations were fixed earlier): a uuid
with a trailing blank manufactured a duplicate candidate of one
episode, "personal<blank>" split a real duplicate across a parallel
partition, "unknown<blank>" slipped past the unknown exclusion, a
blank-only id attested, and a stored entity name "alice<blank>" was
silently canonicalised onto "alice" as a merge candidate instead of
being excluded. The invisible Mn modifiers (Mongolian FVS, Egyptian
mirror/damaged, Khitan filler) did the same on the stored-name
surface, where _has_invisible never saw them. Egyptian lost sign
U+13443 and the real notehead U+1D158 are visible and stay legal.
"""
import pytest

from core.dedupe_review import (
    _clean_id, entity_candidate_report, episode_candidate_report)
from tests.support.egyptian import LOST_SIGN

_BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
_FORMAT_MN = ["\u180b", "\u180c", "\u180d", "\u180f",
              "\U00013440", "\U00013447", "\U00013455", "\U00016fe4"]
_EP = {"uuid": "a1", "group_id": "personal", "text": "hello world"}


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_id_invisible_twin_refused(glyph):
    assert _clean_id("a1" + glyph) is None
    assert _clean_id("personal" + glyph) is None
    assert _clean_id("unknown" + glyph) is None


@pytest.mark.parametrize("glyph", _BLANKS)
def test_blank_only_id_refused(glyph):
    assert _clean_id(glyph) is None


@pytest.mark.parametrize("glyph", _BLANKS)
def test_uuid_blank_twin_makes_no_duplicate_candidate(glyph):
    report = episode_candidate_report(
        [_EP, {**_EP, "uuid": "a1" + glyph}])
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 1


@pytest.mark.parametrize("glyph", _BLANKS)
def test_group_blank_twin_excluded_not_split(glyph):
    report = episode_candidate_report(
        [_EP, {**_EP, "uuid": "a2", "group_id": "personal" + glyph}])
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 1


@pytest.mark.parametrize("glyph", _BLANKS)
def test_unknown_blank_group_excluded(glyph):
    report = episode_candidate_report(
        [{**_EP, "group_id": "unknown" + glyph},
         {**_EP, "uuid": "a2", "group_id": "unknown" + glyph}])
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 2


@pytest.mark.parametrize("glyph", _BLANKS + _FORMAT_MN)
def test_stored_name_invisible_twin_excluded_not_merged(glyph):
    report = entity_candidate_report([
        {"uuid": "a1", "group_id": "g", "normalized_name": "alice"},
        {"uuid": "a2", "group_id": "g",
         "normalized_name": "alice" + glyph}])
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 1


@pytest.mark.parametrize("glyph", _BLANKS)
def test_blank_only_name_excluded(glyph):
    report = entity_candidate_report([
        {"uuid": "a1", "group_id": "g", "normalized_name": glyph},
        {"uuid": "a2", "group_id": "g", "normalized_name": glyph}])
    assert report["candidate_total"] == 0
    assert report["excluded_total"] == 2


def test_honest_rows_still_work():
    assert _clean_id(f"velan{LOST_SIGN}") == f"velan{LOST_SIGN}"
    assert _clean_id("note\U0001d158") == "note\U0001d158"
    assert _clean_id("café") == "café"
    assert _clean_id("Велан") == "Велан"
    report = episode_candidate_report([_EP, {**_EP, "uuid": "a2"}])
    assert report["candidate_total"] == 1
    assert report["candidate_groups"][0]["authorized_to_delete"] is False
    report = entity_candidate_report([
        {"uuid": "a1", "group_id": "g", "normalized_name": "alice"},
        {"uuid": "a2", "group_id": "g", "normalized_name": "alice"}])
    assert report["candidate_total"] == 1
    assert report["candidate_groups"][0]["authorized_to_merge"] is False
