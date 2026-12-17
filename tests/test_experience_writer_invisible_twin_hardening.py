"""Writer is the last boundary: model_construct must not mint invisible twins."""
import asyncio
from types import SimpleNamespace

import pytest

from experience.models import ExperienceIngestRequest
from experience.writer import compute_context_hash, ingest_experience


class _Driver:
    def __init__(self, guard_records=None, hang=False):
        self.calls = []
        self.guard_records = guard_records
        self.hang = hang

    async def execute_query(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if self.hang:
            await asyncio.sleep(3600)
        if "FractalErasure" in query and self.guard_records is not None:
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
    result = asyncio.run(
        ingest_experience(SimpleNamespace(driver=driver), req))
    return result, driver


@pytest.mark.parametrize("run_id", [
    "run\ue000", "run\u2800", "run\u3164", "run\u034f", "run\ufffc",
    "run\u00a0x", "\u0301", "\ue000", "adm\u0430in",  # Cyrillic а in Latin
])
def test_invisible_or_mixed_run_id_refused_before_writes(run_id):
    driver = _Driver()
    with pytest.raises(ValueError):
        _run(_req(run_id=run_id), driver)
    assert driver.calls == []


def test_nfd_run_id_is_same_run_as_nfc():
    result, _ = _run(_req(run_id="cafe\u0301"))
    assert result["run_id"] == "café"


@pytest.mark.parametrize("kw", [
    {"project": "proj\ue000"}, {"repo": "repo\u2800"},
    {"branch": "main\ue000"}, {"affected_files": ["a\ue000.py"]},
])
def test_invisible_identity_fields_refused_before_writes(kw):
    driver = _Driver()
    with pytest.raises(ValueError):
        _run(_req(**kw), driver)
    assert driver.calls == []


def test_nfd_project_and_file_fold_to_nfc():
    _, driver = _run(_req(project="cafe\u0301",
                          affected_files=["cafe\u0301.py"]))
    names = [kw.get("name") for _, kw in driver.calls if kw.get("name")]
    assert "café" in names


def test_context_hash_nfd_and_invisible_twin_match_honest():
    honest = compute_context_hash(_req(repo="café", stack={"python": "3"}))
    nfd = compute_context_hash(_req(repo="cafe\u0301", stack={"python": "3"}))
    twin = compute_context_hash(
        _req(repo="café\ue000", stack={"python\u2800": "3"}))
    assert honest == nfd == twin


def test_evil_stack_dict_cannot_invent_entries():
    class EvilDict(dict):
        def items(self):
            return [("python", "3.12")]

    empty = compute_context_hash(_req(stack={}))
    assert compute_context_hash(_req(stack=EvilDict())) == empty


def test_guard_lying_containers_cannot_hide_tombstone():
    class LyingRow(dict):
        def __getitem__(self, key):
            return False

    class LyingList(list):
        def __getitem__(self, index):
            return {"deleted": False, "quarantined": False,
                    "tombstoned": False}

    row = LyingRow(deleted=False, quarantined=False, tombstoned=True)
    with pytest.raises(ValueError, match="erased or quarantined"):
        _run(_req(), _Driver(guard_records=[row]))
    records = LyingList([{"deleted": True, "quarantined": False,
                          "tombstoned": False}])
    with pytest.raises(ValueError, match="erased or quarantined"):
        _run(_req(), _Driver(guard_records=records))


def test_hung_driver_times_out(monkeypatch):
    monkeypatch.setattr("experience.writer._DRIVER_TIMEOUT_S", 0.05)
    with pytest.raises((asyncio.TimeoutError, TimeoutError)):
        _run(_req(), _Driver(hang=True))


def test_honest_cyrillic_run_id_kept():
    result, _ = _run(_req(run_id="прогон-1", project="Проект"))
    assert result["run_id"] == "прогон-1"
