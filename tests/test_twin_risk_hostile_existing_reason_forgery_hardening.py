"""Twin-risk hostile-existing + forged-reason hardening (2026-12-17).

Probe HOLES=12/12: a hostile ``existing`` iterable/generator raising
KeyboardInterrupt/SystemExit/custom BaseException escaped verbatim
with its (secret-bearing) message; an empty ``existing`` let a bogus
context pass silently as "no twins"; and a forged ``reason`` such as
"auto-merge authorised" rode on an honest emitted row, minting a
detector verdict it never gave. Iteration now fails closed clean,
context is refused up front, and reason is bound to the exact
strings the detector emits per row. Flag-only semantics unchanged:
auto_merge stays structurally False, nothing merges.
"""
import pickle

import pytest

from core.twin_risk import TwinRisk, assess_twin_risk, flag_twin_candidates

SECRET = "SECRET-xyz"


class _Forged(BaseException):
    pass


def _exc(kind):
    return {"ki": KeyboardInterrupt, "se": SystemExit,
            "forged": _Forged}[kind](SECRET)


@pytest.mark.parametrize("kind", ["ki", "se", "forged"])
def test_hostile_generator_fails_closed_clean(kind):
    def gen():
        yield "burn"
        raise _exc(kind)

    with pytest.raises(ValueError) as caught:
        flag_twin_candidates("bum", gen())
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("kind", ["ki", "se", "forged"])
def test_hostile_iter_fails_closed_clean(kind):
    class Evil:
        def __iter__(self):
            raise _exc(kind)

    with pytest.raises(ValueError) as caught:
        flag_twin_candidates("bum", Evil())
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("kind", ["ki", "se", "forged"])
def test_hostile_next_fails_closed_clean(kind):
    class Evil:
        def __iter__(self):
            return self

        def __next__(self):
            raise _exc(kind)

    with pytest.raises(ValueError) as caught:
        flag_twin_candidates("bum", Evil())
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("context", ["bogus", "", 123, None])
def test_empty_existing_still_refuses_bad_context(context):
    with pytest.raises(ValueError):
        flag_twin_candidates("bum", [], context=context)


def test_forged_reason_on_honest_row_refused():
    with pytest.raises(ValueError):
        TwinRisk("unrelated", "none", 0.0, 0.0, False, False,
                 "AUTO-MERGE AUTHORISED by Velan " + SECRET)
    # A genuine reason from another row is still a forgery here.
    with pytest.raises(ValueError):
        TwinRisk("identical", "identical", 1.0, 0.0, False, False,
                 "empty token")


def test_honest_paths_and_pickle_round_trip_kept():
    assert assess_twin_risk("burn", "bum").flag is True
    assert assess_twin_risk("admin", "admin").kind == "identical"
    assert flag_twin_candidates("bum", []) == []
    flagged = flag_twin_candidates("bum", ["burn", "burn", "zzz"])
    assert [token for token, _ in flagged] == ["burn"]
    assert flagged[0][1].auto_merge is False
    assert pickle.loads(pickle.dumps(flagged[0][1])) == flagged[0][1]
    with pytest.raises(ValueError):
        flag_twin_candidates("x", ["y"] * 10_001)
