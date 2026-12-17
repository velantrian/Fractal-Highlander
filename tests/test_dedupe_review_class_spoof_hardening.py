"""Hostile __class__ classification mirror (2026-12-17 probe).

isinstance consults __class__, so a hostile property raising
KeyboardInterrupt/SystemExit/custom BaseException escaped the report
verbatim with its secret: top-level argument, row, and uuid/text/name
field values. Sync pure classification, no await point: a forged
BaseException is just "not that type" (honest exclusion, or a clean
TypeError for the top-level argument).
"""
import pytest

from core.dedupe_review import entity_candidate_report, episode_candidate_report

SECRET = "SECRET_CLASS_SPOOF"


class _Evil(BaseException):
    pass


def _hostile(kind):
    exc = {"ki": KeyboardInterrupt(SECRET), "se": SystemExit(SECRET),
           "evil": _Evil(SECRET)}[kind]

    class Hostile:
        @property
        def __class__(self):
            raise exc

    return Hostile()


@pytest.mark.parametrize("kind", ["ki", "se", "evil"])
@pytest.mark.parametrize("report", [episode_candidate_report,
                                    entity_candidate_report])
def test_hostile_top_level_argument_is_clean_type_error(kind, report):
    with pytest.raises(TypeError) as caught:
        report(_hostile(kind))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("kind", ["ki", "se", "evil"])
@pytest.mark.parametrize("report", [episode_candidate_report,
                                    entity_candidate_report])
def test_hostile_row_is_excluded_not_raised(kind, report):
    result = report([_hostile(kind)])
    assert result["excluded_total"] == 1
    assert result["candidate_total"] == 0
    assert SECRET not in str(result)


@pytest.mark.parametrize("kind", ["ki", "se", "evil"])
@pytest.mark.parametrize("field", ["uuid", "group_id", "text"])
def test_hostile_episode_field_is_excluded(kind, field):
    row = {"uuid": "u1", "group_id": "g1", "text": "hello world"}
    row[field] = _hostile(kind)
    result = episode_candidate_report([row])
    assert result["candidate_total"] == 0
    assert result["excluded_total"] == 1
    assert SECRET not in str(result)


@pytest.mark.parametrize("kind", ["ki", "se", "evil"])
@pytest.mark.parametrize("field", ["uuid", "group_id", "normalized_name"])
def test_hostile_entity_field_is_excluded(kind, field):
    row = {"uuid": "u1", "group_id": "g1", "normalized_name": "alice"}
    row[field] = _hostile(kind)
    result = entity_candidate_report([row])
    assert result["candidate_total"] == 0
    assert result["excluded_total"] == 1
    assert SECRET not in str(result)


def test_honest_reports_unchanged():
    episodes = [{"uuid": "u1", "group_id": "g1", "text": "hello"},
                {"uuid": "u2", "group_id": "g1", "text": "hello"}]
    assert episode_candidate_report(episodes)["candidate_total"] == 1
    entities = [{"uuid": "u1", "group_id": "g1", "normalized_name": "alice"},
                {"uuid": "u2", "group_id": "g1", "normalized_name": "alice"}]
    assert entity_candidate_report(entities)["candidate_total"] == 1
