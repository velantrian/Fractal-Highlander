"""experience/writer hostile __class__: classification must not consult it.

Probed 2026-12-17 (HOLES=39/52, twice): a hostile __class__ property
raising RuntimeError/KeyboardInterrupt/SystemExit with a secret escaped
verbatim through _plain_str, _snapshot_list, _norm, _plain_stack,
_canonical_string_list, compute_context_hash, canonical_tool_args,
_hashable_stack_value and ingest run_id; a spoofed __class__ crashed
base-class reads with raw descriptor TypeErrors; a hostile provenance
__bool__ leaked too. Fixed by real-type classification
(_real_isinstance) at every isinstance site, provenance type gates,
fail-closed canonical/tool-args/stack JSON encoding, _safe_str, and an
erasure-guard flag read that refuses instead of failing open. Honest
str/list/dict subclasses still pass via base-class reads.
"""
import asyncio
from types import SimpleNamespace as NS

import pytest

from experience import writer as w
from experience.models import ExperienceIngestRequest

SECRET = "SECRET-LEAK-0905"
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


def _spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls
    return S()


@pytest.mark.parametrize("exc", EXCS)
def test_plain_str_and_snapshot_fail_clean(exc):
    with pytest.raises(TypeError) as e1:
        w._plain_str(_hostile(exc), "f")
    assert SECRET not in str(e1.value)
    with pytest.raises(TypeError) as e2:
        w._snapshot_list(_hostile(exc), "f")
    assert SECRET not in str(e2.value)


@pytest.mark.parametrize("exc", EXCS)
def test_norm_and_plain_stack_fail_closed(exc):
    assert w._norm(_hostile(exc)) == ""
    assert w._plain_stack(_hostile(exc)) == {}


@pytest.mark.parametrize("exc", EXCS)
def test_tags_and_truncate_fail_clean(exc):
    with pytest.raises(TypeError):
        w._canonical_string_list([_hostile(exc)])
    with pytest.raises(TypeError):
        w._truncate(_hostile(exc))


@pytest.mark.parametrize("exc", EXCS)
def test_compute_context_hash_hostile_stack_and_repo(exc):
    digest = w.compute_context_hash(
        NS(stack=_hostile(exc), repo=None, project=None, task_type=None))
    assert len(digest) == 64
    with pytest.raises(TypeError) as err:
        w.compute_context_hash(
            NS(stack=None, repo=_hostile(exc), project=None, task_type=None))
    assert SECRET not in str(err.value)


@pytest.mark.parametrize("exc", EXCS)
def test_tool_args_and_hashable_hostile(exc):
    with pytest.raises(TypeError) as err:
        w.canonical_tool_args(_hostile(exc))
    assert SECRET not in str(err.value)
    assert SECRET not in repr(w._hashable_stack_value(_hostile(exc)))
    with pytest.raises(TypeError):
        w.canonical_tool_args({"nested": _hostile(exc)})


@pytest.mark.parametrize("exc", EXCS)
def test_provenance_bool_hook_fails_clean(exc):
    class BoolEvil:
        def __bool__(self):
            raise exc(SECRET)
    with pytest.raises(TypeError) as err:
        w.build_experience_provenance_envelope(NS(
            provenance=BoolEvil(), tool_calls=[],
            repo=None, branch=None, commit=None))
    assert SECRET not in str(err.value)


@pytest.mark.parametrize("exc", EXCS)
def test_ingest_run_id_hostile_fails_clean(exc):
    req = ExperienceIngestRequest.model_construct(run_id=_hostile(exc))
    with pytest.raises(TypeError) as err:
        asyncio.run(w.ingest_experience(NS(driver=None), req))
    assert SECRET not in str(err.value)


def test_spoofed_class_attests_nothing():
    with pytest.raises(TypeError):
        w._plain_str(_spoof(str), "f")
    with pytest.raises(TypeError):
        w._snapshot_list(_spoof(list), "f")
    assert w._norm(_spoof(str)) == ""
    assert w._plain_stack(_spoof(dict)) == {}
    with pytest.raises(TypeError):
        w.canonical_tool_args(_spoof(dict))


def test_honest_subclasses_still_pass():
    class MyStr(str):
        pass

    class MyList(list):
        pass

    class MyDict(dict):
        pass

    assert w._plain_str(MyStr("abc"), "f") == "abc"
    assert w._snapshot_list(MyList([1, 2]), "f") == [1, 2]
    assert w._plain_stack(MyDict(a=1)) == {"a": 1}
    assert w._norm(MyStr(" AbC ")) == "abc"
    assert w._canonical_string_list(MyList([MyStr("read")])) == ["read"]
