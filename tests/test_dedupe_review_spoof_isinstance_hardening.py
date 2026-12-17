"""Spoofed-__class__ residual in dedupe_review (2026-12-17 probe).

_isinstance_safe used try/isinstance: a raising __class__ was guarded,
but a spoofed __class__=str/list/tuple passed and then crashed the
unbound base-class read with a raw TypeError; a raising-__class__
object with an inventing __iter__ fell through to the generic stream
arm and attested rows it never stored. Classification is now by real
type, and the generic arm requires the __class__ claim to be real.
Honest subclasses and generators are unchanged.
"""
import pytest

from core import dedupe_review as dr


class _Spoof:
    def __init__(self, cls):
        self._cls = cls

    @property
    def __class__(self):
        return self._cls


class _Raising:
    @property
    def __class__(self):
        raise KeyboardInterrupt("SECRET")


class _RaisingIter:
    @property
    def __class__(self):
        raise KeyboardInterrupt("SECRET")

    def __iter__(self):
        return iter([{"uuid": "invented", "group_id": "g", "text": "hi"}])


class _SpoofIter:
    @property
    def __class__(self):
        return list

    def __iter__(self):
        return iter([{"uuid": "invented", "group_id": "g", "text": "hi"}])


@pytest.mark.parametrize("cls", [str, list, tuple, dict, bytes])
def test_spoofed_class_attests_nothing(cls):
    assert dr._isinstance_safe(_Spoof(cls), cls) is False


def test_raising_class_attests_nothing():
    assert dr._isinstance_safe(_Raising(), str) is False


def test_spoof_str_clean_id_and_charge_are_clean():
    assert dr._clean_id(_Spoof(str)) is None
    assert dr._nonascii_charge(_Spoof(str)) == 0


@pytest.mark.parametrize("cls", [list, tuple, dict])
def test_spoof_container_stream_is_clean_type_error(cls):
    with pytest.raises(TypeError, match="must be a list of dicts"):
        dr._RowStream(_Spoof(cls), "rows")


@pytest.mark.parametrize("factory", [_RaisingIter, _SpoofIter],
                         ids=["raising", "spoof"])
@pytest.mark.parametrize(
    "report", [dr.episode_candidate_report, dr.entity_candidate_report],
    ids=["episodes", "entities"])
def test_inventing_stream_with_false_class_claim_refused(factory, report):
    with pytest.raises(TypeError, match="must be a list of dicts"):
        report(factory())


def test_spoof_row_and_field_excluded_not_raised():
    report = dr.episode_candidate_report(
        [_Spoof(dict),
         {"uuid": _Spoof(str), "group_id": "g", "text": "hello"}])
    assert report["rows_scanned"] == 2
    assert report["candidate_total"] == 0


def test_honest_subclasses_and_generator_unchanged():
    class HonestStr(str):
        pass

    class HonestList(list):
        pass

    assert dr._clean_id(HonestStr("abc-1")) == "abc-1"
    rows = [{"uuid": "a1", "group_id": "g", "text": "hello world"}]
    assert list(dr._RowStream(HonestList(rows), "rows")) == rows
    report = dr.episode_candidate_report(iter(rows))
    assert report["rows_scanned"] == 1
    assert report["body_chars_scanned"] == 11
