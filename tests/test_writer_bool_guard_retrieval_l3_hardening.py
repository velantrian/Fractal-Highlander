"""Writer bool-lying/guard-len, retrieval receipt twins, L3 whitespace.

2026-12-16 autonomous cycle: a list subclass with lying __len__ hid an
erased-run guard row and resurrected it; __bool__-lying str/dict
subclasses (model_construct) silently rewrote run identity, stack and
context hash; separator/wrap twins of the applicability receipt key
rode through retrieval; L3 laundered NBSP/newline/tab entity names into
the plain-space identity L2 refuses.
"""
import asyncio
from types import SimpleNamespace

import pytest

from experience.models import ExperienceIngestRequest
from experience.retrieval import filter_success_patterns_for_environment
from experience.writer import compute_context_hash, ingest_experience
from layers.l3_fractal import _clean_entity


@pytest.fixture(autouse=True)
def _config(monkeypatch):
    monkeypatch.setattr(
        "experience.writer.get_config",
        lambda: SimpleNamespace(memory=SimpleNamespace(experience_group_id="experience")),
    )


class _FalseStr(str):
    def __bool__(self):
        return False


class _FalseDict(dict):
    def __bool__(self):
        return False


class _Driver:
    def __init__(self, guard_records=None):
        self.calls = []
        self.guard_records = [] if guard_records is None else guard_records

    async def execute_query(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if "FractalErasure" in query:
            return SimpleNamespace(records=self.guard_records)
        return SimpleNamespace(records=[])


def _req(**kw):
    base = dict(
        goal="g", tool_calls=[], test_runs=[], errors=[], affected_files=[],
        stack={}, quality_score=None, duration_ms=None, started_at=None,
        ended_at=None, task_type="t", project=None, repo=None, branch=None,
        commit=None, error_type=None, provenance=None, status="success",
        run_id="r-1",
    )
    base.update(kw)
    return ExperienceIngestRequest.model_construct(**base)


def _run(req, driver=None):
    driver = driver or _Driver()
    result = asyncio.run(ingest_experience(SimpleNamespace(driver=driver), req))
    return result, driver


def test_guard_list_lying_len_cannot_resurrect_erased_run():
    class EvilList(list):
        def __len__(self):
            return 0

    guard = EvilList([{"deleted": True, "quarantined": False, "tombstoned": False}])
    driver = _Driver(guard_records=guard)
    with pytest.raises(ValueError, match="erased"):
        _run(_req(run_id="erased1"), driver)
    # Only the guard query ran; no write queries.
    assert len(driver.calls) == 1


def test_guard_list_raising_len_does_not_crash_ingest():
    class BoomList(list):
        def __len__(self):
            raise RuntimeError("boom")

    guard = BoomList([{"deleted": False, "quarantined": False, "tombstoned": False}])
    result, _ = _run(_req(run_id="ok1"), _Driver(guard_records=guard))
    assert result["run_id"] == "ok1"


def test_bool_lying_run_id_keeps_identity():
    result, driver = _run(_req(run_id=_FalseStr("run-abc")))
    assert result["run_id"] == "run-abc"


def test_bool_lying_stack_is_stored():
    result, driver = _run(_req(stack=_FalseDict(lang="python")))
    merge = [kw for q, kw in driver.calls if "MERGE (tr:TaskRun" in q][0]
    assert '"lang": "python"' in merge["stack_json"] or '"lang":"python"' in merge["stack_json"]


def test_bool_lying_context_fields_hash_like_honest():
    lying = _req(task_type=_FalseStr("coding"), repo=_FalseStr("repo1"),
                 project=_FalseStr("proj1"), stack=_FalseDict(lang="python"))
    honest = _req(task_type="coding", repo="repo1", project="proj1",
                  stack={"lang": "python"})
    assert compute_context_hash(lying) == compute_context_hash(honest)


def test_bool_lying_goal_is_stored():
    result, driver = _run(_req(goal=_FalseStr("real goal")))
    merge = [kw for q, kw in driver.calls if "MERGE (tr:TaskRun" in q][0]
    assert merge["goal"] == "real goal"


@pytest.mark.parametrize("key", [
    "applicability:", "[applicability]", "(applicability)",
    "applicability/", "appli cability", "applicability.",
])
def test_receipt_separator_wrap_twins_stripped(key):
    rows = filter_success_patterns_for_environment(
        [{"run_id": "r1", "goal": "x", key: {"applicable": True}}])
    assert key not in rows[0]
    assert rows[0]["run_id"] == "r1"


def test_receipt_twin_stripped_when_constrained():
    rows = filter_success_patterns_for_environment(
        [{"run_id": "r1", "tools": ["git"], "applicability:": {"applicable": True}}],
        available_tools=["git"])
    assert "applicability:" not in rows[0]
    assert rows[0]["applicability"]["applicable"] is True


@pytest.mark.parametrize("name", [
    "Atlas\u00a0Prime", "Atlas\nPrime", "Atlas\tPrime", "Atlas\u2028Prime",
])
def test_l3_entity_whitespace_twins_refused(name):
    with pytest.raises(ValueError):
        _clean_entity(name)


def test_l3_entity_honest_names_stay_legal():
    assert _clean_entity("Atlas Prime") == "Atlas Prime"
    assert _clean_entity("  Atlas Prime  ") == "Atlas Prime"
    assert _clean_entity("café") == "café"
    # Double space is a distinct spelling L2 also keeps: preserve, never
    # collapse into the single-space partition.
    assert _clean_entity("Atlas  Prime") == "Atlas  Prime"
