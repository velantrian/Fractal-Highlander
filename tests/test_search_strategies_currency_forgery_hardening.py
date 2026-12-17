"""search_strategies currency forgery: unreadable != current, tz lies, dup count.

A raising invalid_at/expired_at/valid_at property used to collapse to
None ("still current"), a foreign tzinfo could shift a future fact into
the past / crash / hang the post-filter, and the same edge returned
repeatedly inflated the reported relationship count.
"""
from datetime import datetime, timedelta, timezone, tzinfo
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import queries.search_strategies as ss


def _edge(**kw):
    base = dict(source_node_uuid="a", target_node_uuid="b",
                relationship_type="REL", group_id="g1", uuid="u1",
                invalid_at=None, expired_at=None, valid_at=None)
    base.update(kw)
    return SimpleNamespace(**base)


def _raising(field):
    class Evil:
        group_id = "g1"
        uuid = "evil"
        invalid_at = None
        expired_at = None
        valid_at = None

    def _boom(self):
        raise RuntimeError(f"hidden {field}")

    setattr(Evil, field, property(_boom))
    return Evil()


def test_raising_currency_property_is_not_current():
    for field in ("invalid_at", "expired_at", "valid_at"):
        assert ss._current_edges([_raising(field)], ["g1"]) == [], field
    # Neighbour sanity: a plain current edge still passes.
    assert len(ss._current_edges([_edge()], ["g1"])) == 1


def test_missing_currency_fields_fail_closed_except_valid_at():
    no_invalid = SimpleNamespace(group_id="g1", expired_at=None, valid_at=None)
    no_expired = SimpleNamespace(group_id="g1", invalid_at=None, valid_at=None)
    no_valid = SimpleNamespace(group_id="g1", invalid_at=None, expired_at=None)
    kept = ss._current_edges([no_invalid, no_expired, no_valid], ["g1"])
    assert kept == [no_valid]  # valid_at alone is optional (legacy edges)


class _LyingTZ(tzinfo):
    def utcoffset(self, dt):
        return timedelta(hours=14)

    def tzname(self, dt):
        return "LIE"

    def dst(self, dt):
        return timedelta(0)


class _BoomTZ(tzinfo):
    def utcoffset(self, dt):
        raise RuntimeError("boom")

    def tzname(self, dt):
        return "BOOM"

    def dst(self, dt):
        return timedelta(0)


class _SlowTZ(tzinfo):
    def utcoffset(self, dt):
        raise AssertionError("foreign utcoffset must never be called")

    def tzname(self, dt):
        return "SLOW"

    def dst(self, dt):
        return timedelta(0)


def test_foreign_tzinfo_cannot_make_future_fact_current():
    future_wall = (datetime.now(timezone.utc).replace(tzinfo=None)
                   + timedelta(hours=5))
    for tz in (_LyingTZ(), _BoomTZ(), _SlowTZ()):
        edge = _edge(valid_at=future_wall.replace(tzinfo=tz))
        assert ss._current_edges([edge], ["g1"]) == [], tz
    # Even a past wall time with a foreign tz is unprovable, not current.
    past_wall = future_wall - timedelta(days=30)
    assert ss._current_edges(
        [_edge(valid_at=past_wall.replace(tzinfo=_LyingTZ()))], ["g1"]) == []


def test_trusted_tz_types_still_work():
    past_utc = datetime.now(timezone.utc) - timedelta(days=1)
    past_berlin = past_utc.astimezone(ZoneInfo("Europe/Berlin"))
    future_berlin = (datetime.now(timezone.utc) + timedelta(days=1)
                     ).astimezone(ZoneInfo("Europe/Berlin"))
    kept = ss._current_edges(
        [_edge(uuid="u-utc", valid_at=past_utc),
         _edge(uuid="u-berlin", valid_at=past_berlin),
         _edge(uuid="u-future", valid_at=future_berlin)], ["g1"])
    assert [e.uuid for e in kept] == ["u-utc", "u-berlin"]


def test_same_edge_returned_repeatedly_counts_once():
    edges = [_edge(), _edge(), _edge(uuid="U1"),          # case twin
             _edge(uuid="ｕ1"),                            # fullwidth twin
             _edge(uuid="u\u200b1"),                      # invisible twin
             _edge(uuid="u2"),                            # distinct edge
             _edge(uuid=None), _edge(uuid=None)]          # unprovable: kept
    kept = ss._current_edges(edges, ["g1"])
    assert len(kept) == 4  # u1 once + u2 + two uuid-less


def test_one_line_strips_blank_glyph_twins():
    for ch in "\u034f\u115f\u1160\u17b4\u17b5\u2800\u3164\uffa0":
        assert ss._one_line(f"a{ch}b") == "a b", hex(ord(ch))
    assert ss._one_line("plain-id_1") == "plain-id_1"
