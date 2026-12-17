"""NFKC-expansion budget for dedupe_review (probed 2026-12-16).

The total body budget counted raw chars only, but normalize_text
NFKC-expands some glyphs many-fold (U+FDFA -> 18 chars): 4 bodies of
200k raw chars became 14.4M normalized chars at ~200x the ASCII cost
while the report attested truncated=False. The normalized length is
now charged to the same budget; the crossing row is not attested.
"""
import core.dedupe_review as dr

FDFA = "\ufdfa"  # NFKC-expands to 18 chars


def _ep(uid, text, group="g"):
    return {"uuid": uid, "group_id": group, "text": text}


def test_expansion_crossing_budget_truncates_honestly(monkeypatch):
    # Raw total 4 chars fits a budget of 40; normalized 4*18=72 does not.
    monkeypatch.setattr(dr, "MAX_TOTAL_BODY_CHARS", 40)
    report = dr.episode_candidate_report(
        [_ep("a", FDFA * 2), _ep("b", FDFA * 2)])
    assert report["truncated"] is True
    assert report["rows_scanned"] == 1
    assert report["candidate_total"] == 0


def test_expansion_within_budget_still_dedupes(monkeypatch):
    monkeypatch.setattr(dr, "MAX_TOTAL_BODY_CHARS", 72)
    report = dr.episode_candidate_report(
        [_ep("a", FDFA * 2), _ep("b", FDFA * 2)])
    assert report["truncated"] is False
    assert report["rows_scanned"] == 2
    assert report["candidate_total"] == 1


def test_stream_not_pulled_past_expansion_budget(monkeypatch):
    monkeypatch.setattr(dr, "MAX_TOTAL_BODY_CHARS", 40)
    pulled = []

    def gen():
        for uid in ("a", "b", "c"):
            pulled.append(uid)
            yield _ep(uid, FDFA * 2)

    report = dr.episode_candidate_report(gen())
    assert report["truncated"] is True
    assert pulled == ["a", "b"]


def test_honest_ligature_text_unaffected():
    report = dr.episode_candidate_report(
        [_ep("a", "ﬁle note"), _ep("b", "ﬁle note")])
    assert report["truncated"] is False
    assert report["candidate_total"] == 1
