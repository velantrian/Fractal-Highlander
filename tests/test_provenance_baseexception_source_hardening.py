"""BaseException source mirror in provenance (2026-12-17 probe).

_sources() caught only Exception from the caller-supplied iterable,
so a hostile __iter__/__next__/generator raising KeyboardInterrupt,
SystemExit or a custom BaseException escaped verbatim with its
(possibly secret-bearing) message; a hostile __class__ property did
the same out of the isinstance classification before any guard ran.
Same mirror closed in core/custom_entities, core/dedupe_review and
core/memory_lifecycle. Sync surface only: no await point, so no
genuine cancellation is swallowed. Honest ids are unchanged.
"""

import pytest

from core.provenance import build_provenance_record, provenance_id

SECRET = "bolt://user:SECRET@host"


class _Boom(BaseException):
    pass


def _exceptions():
    return [KeyboardInterrupt(SECRET), SystemExit(SECRET), _Boom(SECRET)]


def _call(source_ids):
    return provenance_id(kind="derived", source_ids=source_ids,
                         activity="synthesis", agent="velan")


@pytest.mark.parametrize("exc", _exceptions(), ids=lambda e: type(e).__name__)
def test_hostile_iter_baseexception_clean(exc):
    class BadIter:
        def __iter__(self):
            raise exc

    with pytest.raises(ValueError) as caught:
        _call(BadIter())
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", _exceptions(), ids=lambda e: type(e).__name__)
def test_hostile_next_first_baseexception_clean(exc):
    class BadNext:
        def __iter__(self):
            return self

        def __next__(self):
            raise exc

    with pytest.raises(ValueError) as caught:
        _call(BadNext())
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", _exceptions(), ids=lambda e: type(e).__name__)
def test_mid_stream_baseexception_clean(exc):
    class MidStream:
        def __init__(self):
            self.n = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.n += 1
            if self.n == 1:
                return "ep:1"
            raise exc

    with pytest.raises(ValueError) as caught:
        _call(MidStream())
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", _exceptions(), ids=lambda e: type(e).__name__)
def test_generator_baseexception_clean(exc):
    def gen():
        yield "ep:1"
        raise exc

    with pytest.raises(ValueError) as caught:
        _call(gen())
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("exc", _exceptions(), ids=lambda e: type(e).__name__)
def test_class_spoof_baseexception_clean(exc):
    class ClassSpoof:
        @property
        def __class__(self):
            raise exc

    with pytest.raises(TypeError) as caught:
        _call(ClassSpoof())
    assert SECRET not in str(caught.value)


def test_honest_controls_unchanged():
    assert _call(["ep:1", "ep:2"]) == (
        "prov:derived:"
        "a0237c7452d8fcac4909c3759522f320a1149797c67ee5b2f6b36b79d11a5491")
    assert _call(iter(["ep:1"])) == (
        "prov:derived:"
        "cce4ab5ddf801e89d546d428e83c178ac0438ed4e479ee1d8493727b7beec8fe")
    record = build_provenance_record(
        kind="derived", source_ids=["ep:1"], activity="synthesis",
        agent="velan")
    assert record["source_ids"] == ["ep:1"]
    with pytest.raises(TypeError):
        _call("ep:1")
    with pytest.raises(TypeError):
        _call({"ep:1": 1})
    with pytest.raises(TypeError):
        _call(123)
