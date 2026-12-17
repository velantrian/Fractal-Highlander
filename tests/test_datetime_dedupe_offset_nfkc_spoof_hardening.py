"""Offset-separator twins, dedupe NFKC separator twins, spoof rows.

Probed 2026-12-16: fromisoformat accepts any single character before
the UTC offset/Z ("12:00:00X+00:00" attested a clean moment, same
class as the fixed date/time separator); dedupe _clean_id waved 9
NFKC separator twins (fullwidth colon/solidus/bar...) into candidate
groups; __class__-spoof rows crashed both dedupe reports instead of
degrading to an honest exclusion.
"""
import pytest

from core.datetime_utils import normalize_dt
from core.dedupe_review import (_clean_id, entity_candidate_report,
                                episode_candidate_report)


@pytest.mark.parametrize("bad", [
    "2023-12-01T12:00:00X+00:00", "2023-12-01T12:00:00 +00:00",
    "2023-12-01T12:00:00_+00:00", "2023-12-01T12:00:00.+00:00",
    "2023-12-01T12:00:00XZ", "20231201T120000X+0000",
    "2023-12-01T12:00:000+00:00",
])
def test_offset_separator_twin_refused(bad):
    assert normalize_dt(bad) is None


@pytest.mark.parametrize("good", [
    "2023-12-01T12:00:00+00:00", "2023-12-01T12:00:00Z",
    "2023-12-01T12:00+03:00", "2023-12-01T12:00:00.5+00:00",
    "20231201T120000+0000",
])
def test_honest_offset_kept(good):
    assert normalize_dt(good) is not None


@pytest.mark.parametrize("ch", ["\ufe13", "\ufe55", "\uff1a", "\uff5c",
                                "\uff0f", "\ufe33", "\ufe34", "\ufe19",
                                "\ufe30"])
def test_dedupe_nfkc_separator_twin_excluded(ch):
    assert _clean_id(f"personal{ch}x") is None


@pytest.mark.parametrize("good", ["personal:x", "personal|x", "personal.x",
                                  "personal-x", "personal_x"])
def test_dedupe_honest_separators_kept(good):
    assert _clean_id(good) == good


class _SpoofDict:
    __class__ = dict


class _SpoofStr:
    __class__ = str


def test_spoof_rows_excluded_not_crash():
    for report in (episode_candidate_report, entity_candidate_report):
        result = report([_SpoofDict()])
        assert result["excluded_total"] == 1
        assert result["candidate_total"] == 0


def test_spoof_text_excluded_not_crash():
    result = episode_candidate_report(
        [{"uuid": "a1", "group_id": "g", "text": _SpoofStr()}])
    assert result["excluded_total"] == 1
