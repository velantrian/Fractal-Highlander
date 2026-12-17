"""Hostile row-stream BaseException mirror (2026-12-17 probe).

_RowStream caught only TypeError from caller __iter__ and only
Exception from caller next(), so forged KeyboardInterrupt/SystemExit/
custom BaseException (and secret-carrying RuntimeError from __iter__)
escaped verbatim past every caller's except Exception. Sync surface,
no await point: __iter__ failure is a clean TypeError, mid-stream
failure is the honest stream_error/truncated attestation.
"""
import pytest

from core.dedupe_review import entity_candidate_report, episode_candidate_report

SECRET = "SECRET-LEAK"


class _Evil(BaseException):
    pass


def _exc(kind):
    return {"ki": KeyboardInterrupt(SECRET), "se": SystemExit(SECRET),
            "evil": _Evil(SECRET), "rt": RuntimeError(SECRET)}[kind]


@pytest.mark.parametrize("kind", ["ki", "se", "evil", "rt"])
@pytest.mark.parametrize("report", [episode_candidate_report,
                                    entity_candidate_report])
def test_hostile_iter_is_clean_type_error(kind, report):
    class BadIter:
        def __iter__(self):
            raise _exc(kind)

    with pytest.raises(TypeError) as caught:
        report(BadIter())
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("kind", ["ki", "se", "evil", "rt"])
def test_hostile_next_episode_stream_error(kind):
    def gen():
        yield {"uuid": "ep1", "group_id": "g1", "text": "hello world body"}
        raise _exc(kind)

    result = episode_candidate_report(gen())
    assert result["stream_error"] is True
    assert result["truncated"] is True
    assert result["rows_scanned"] == 1


@pytest.mark.parametrize("kind", ["ki", "se", "evil", "rt"])
def test_hostile_next_entity_stream_error(kind):
    def gen():
        yield {"uuid": "e1", "group_id": "g1", "normalized_name": "alice"}
        raise _exc(kind)

    result = entity_candidate_report(gen())
    assert result["stream_error"] is True
    assert result["truncated"] is True
    assert result["rows_scanned"] == 1


def test_honest_controls_unchanged():
    episodes = episode_candidate_report([
        {"uuid": "a1", "group_id": "g", "text": "same body here"},
        {"uuid": "a2", "group_id": "g", "text": "same body here"}])
    assert episodes["candidate_total"] == 1
    assert episodes["truncated"] is False
    assert episodes["stream_error"] is False
    entities = entity_candidate_report([
        {"uuid": "a1", "group_id": "g", "normalized_name": "alice"},
        {"uuid": "a2", "group_id": "g", "normalized_name": "alice"}])
    assert entities["candidate_total"] == 1
