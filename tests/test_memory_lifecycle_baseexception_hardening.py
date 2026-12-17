"""plan_consolidation source-iterator BaseException mirror (2026-12-17).

A hostile generator/__iter__ raising KeyboardInterrupt/SystemExit
escaped verbatim with its message (probe 6/7); only Exception was
converted. The sync surface has no await point, so it now fails
closed to a clean ValueError, as in derived_graph/memory_doctor.
"""

import pytest

from core.memory_lifecycle import plan_consolidation


def _gen_mid(exc):
    yield {"uuid": "acc1"}
    raise exc


def _gen_first(exc):
    raise exc
    yield  # pragma: no cover


class _HostileIter:
    def __init__(self, exc):
        self._exc = exc

    def __iter__(self):
        raise self._exc


@pytest.mark.parametrize("make", [
    lambda: _gen_mid(KeyboardInterrupt("secret-ki")),
    lambda: _gen_mid(SystemExit("secret-se")),
    lambda: _gen_first(KeyboardInterrupt("secret-ki2")),
    lambda: _gen_first(SystemExit(42)),
    lambda: _HostileIter(KeyboardInterrupt("secret-ki3")),
    lambda: _HostileIter(SystemExit("secret-se3")),
    lambda: _gen_mid(ValueError("secret-ve")),
    lambda: _gen_mid(RuntimeError("secret-re")),
])
def test_hostile_candidates_iterable_fails_closed_clean(make):
    with pytest.raises(ValueError) as caught:
        plan_consolidation(make())
    assert "secret" not in str(caught.value)


def test_honest_candidates_still_plan():
    assert plan_consolidation([{"uuid": "acc1"}])["candidate_count"] == 1
    assert plan_consolidation(
        x for x in [{"uuid": "acc1"}])["candidate_count"] == 1
    assert plan_consolidation([])["candidate_count"] == 0
