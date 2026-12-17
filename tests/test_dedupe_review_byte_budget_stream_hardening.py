"""Byte-budget + streaming bounds for dedupe_review (probed 2026-12-16).

MAX_ROWS bounded the row count only: 30 streamed ~1 MB distinct bodies
peaked at ~34.5 MB retained (``_rows`` materialised the whole stream and
``groups`` kept every row dict although only uuids are read), and a
generator of 100k megabyte bodies would normalise/hash ~100 GB while
attesting ``truncated=False``. The scan must stream, keep only
uuid/digest claims, and stop honestly at a total body-char budget.
"""
import gc
import weakref

import core.dedupe_review as dr


def _ep(uid, text, group="g"):
    return {"uuid": uid, "group_id": group, "text": text}


def test_total_body_budget_stops_honestly(monkeypatch):
    monkeypatch.setattr(dr, "MAX_TOTAL_BODY_CHARS", 10)
    report = dr.episode_candidate_report(
        [_ep("a", "aaaa bbbb"), _ep("b", "aaaa bbbb")])
    assert report["truncated"] is True
    assert report["rows_scanned"] == 1
    assert report["body_chars_scanned"] == 9
    assert report["candidate_total"] == 0


def test_exact_budget_is_complete_not_truncated(monkeypatch):
    monkeypatch.setattr(dr, "MAX_TOTAL_BODY_CHARS", 18)
    report = dr.episode_candidate_report(
        [_ep("a", "aaaa bbbb"), _ep("b", "aaaa bbbb")])
    assert report["truncated"] is False
    assert report["rows_scanned"] == 2
    assert report["body_chars_scanned"] == 18
    assert report["candidate_total"] == 1


def test_stream_is_not_pulled_past_the_budget(monkeypatch):
    monkeypatch.setattr(dr, "MAX_TOTAL_BODY_CHARS", 10)
    pulled = []

    def gen():
        for uid in ("a", "b", "c"):
            pulled.append(uid)
            yield _ep(uid, "aaaa bbbb")

    report = dr.episode_candidate_report(gen())
    assert report["truncated"] is True
    # The row that crosses the budget is pulled to prove there is more,
    # but nothing beyond it is consumed.
    assert pulled == ["a", "b"]


def test_bodies_are_not_retained_after_the_report():
    class Body(str):
        pass

    refs = []

    alive_during_scan = []

    def gen():
        for i in range(5):
            body = Body(f"distinct body {i} " + "x" * 10_000)
            refs.append(weakref.ref(body))
            yield _ep(f"u{i}", body)
            # Resumed after the caller processed row i and this frame
            # rebound ``body`` on the next iteration is not yet true, so
            # check the previous body once the next one exists below.
            if i >= 2:
                gc.collect()
                alive_during_scan.append(refs[i - 2]() is not None)

    report = dr.episode_candidate_report(gen())
    assert report["rows_scanned"] == 5
    assert alive_during_scan == [False, False, False]
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_stream_error_still_attested_while_streaming():
    def gen():
        yield _ep("a", "same body")
        yield _ep("b", "same body")
        raise RuntimeError("stream died")

    report = dr.episode_candidate_report(gen())
    assert report["truncated"] is True
    assert report["stream_error"] is True
    assert report["rows_scanned"] == 2
    assert report["candidate_total"] == 1
