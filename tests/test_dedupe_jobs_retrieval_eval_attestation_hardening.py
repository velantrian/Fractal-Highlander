"""Attestation hardening: dedupe/dedupe_entities/jobs/retrieval/eval/erasure script.

Confirmed holes (Страж): mutations attesting success without reading the
driver count, central twin registries not applied whole, silent truncation,
foreign terminal eviction, progress regression, subclass forgery in
datetime/counts/labels, extra merge rows, rounded order sensitivity.
"""
import asyncio
import logging
from datetime import datetime, timezone

import pytest

from queries import dedupe as dd
from queries import dedupe_entities as de
from api import jobs
from experience import retrieval as ret
from eval import agent_memory_adversarial as adv
from scripts import erasure_dry_run as script

# One glyph per central registry class (core.text_utils): separator dash,
# underscore, apostrophe, dot, colon, pipe, backslash, path slash,
# bracket, box, Mc-virama, non-ASCII decimal digit.
TWINS = [
    "‐", "ˍ", "ʼ", "·", "∶", "¦", "∖",
    "⧸", "【", "─", "꧀", "١",
]


class FakeDriver:
    def __init__(self, records):
        self.records = records
        self.calls = []

    async def execute_query(self, query, **kw):
        self.calls.append((query, kw))
        return type("R", (), {"records": self.records})()


# ---------------------------------------------------------------- dedupe

@pytest.mark.parametrize("twin", TWINS)
def test_dedupe_clean_id_refuses_every_twin_class(twin):
    assert dd._clean_id(f"ep{twin}1") is None
    assert dd._clean_id(f"personal{twin}x") is None


def test_dedupe_clean_id_refuses_space_and_path_brackets():
    for bad in ("per sonal", "///", "[personal]", "a/b", "a\\b", "a]b"):
        assert dd._clean_id(bad) is None, bad
    assert dd._clean_id("shell·") is None  # edge dot twin
    assert dd._clean_id("ep:1") == "ep:1"       # honest delimiter stays
    assert dd._clean_id("ep-1.x_y") == "ep-1.x_y"


def test_dedupe_episode_is_not_duplicate_of_its_twin():
    row = lambda uid: {"uuid": uid, "group_id": "personal",
                       "text": "hello world"}
    assert dd.duplicate_groups([row("ep-1"), row("ep‐1")]) == []
    # Real duplicates in the honest namespace still group.
    groups = dd.duplicate_groups([row("ep-1"), row("ep-2")])
    assert len(groups) == 1 and len(groups[0]) == 2


def test_dedupe_mutations_require_attested_count():
    empty = FakeDriver([])
    with pytest.raises(RuntimeError):
        asyncio.run(dd.mark_duplicate(empty, "u1", "u2", group_id="personal"))
    with pytest.raises(RuntimeError):
        asyncio.run(dd.set_fingerprint(empty, "u1", "a" * 64,
                                       group_id="personal"))
    zero = FakeDriver([{"updated": 0}])
    with pytest.raises(RuntimeError):
        asyncio.run(dd.mark_duplicate(zero, "u1", "u2", group_id="personal"))
    two = FakeDriver([{"updated": 2}])
    with pytest.raises(RuntimeError):
        asyncio.run(dd.set_fingerprint(two, "u1", "a" * 64,
                                       group_id="personal"))
    forged = FakeDriver([{"updated": True}])
    with pytest.raises(RuntimeError):
        asyncio.run(dd.mark_duplicate(forged, "u1", "u2", group_id="personal"))
    ok = FakeDriver([{"updated": 1}])
    asyncio.run(dd.mark_duplicate(ok, "u1", "u2", group_id="personal"))
    asyncio.run(dd.set_fingerprint(ok, "u1", "a" * 64, group_id="personal"))
    assert "RETURN count" in ok.calls[0][0]
    assert "RETURN count" in ok.calls[1][0]


def test_dedupe_fetch_truncation_is_flagged_not_silent(monkeypatch):
    monkeypatch.setattr(dd, "_MAX_SCAN", 3)
    rows = [{"uuid": f"u{i}", "text": "hi", "group_id": "personal",
             "created_at": None, "reference_time": None} for i in range(5)]
    result = asyncio.run(dd.fetch_episodes_with_stats(FakeDriver(rows)))
    episodes, malformed = result          # 2-unpack stays compatible
    assert len(episodes) == 3 and malformed == 0
    assert result.truncated is True
    exact = asyncio.run(dd.fetch_episodes_with_stats(FakeDriver(rows[:3])))
    assert exact.truncated is False


def test_dedupe_master_sort_key_hostile_timestamp():
    class Evil:
        def isoformat(self):
            return "0000-00-00"          # would win master selection

    class Boom:
        def isoformat(self):
            raise RuntimeError("boom")

    class EvilDT(datetime):
        def isoformat(self, *a, **k):
            return "0000-00-00"

    honest = {"uuid": "u2", "reference_time": "2026-01-01T00:00:00+00:00"}
    evil = {"uuid": "u1", "reference_time": Evil()}
    boom = {"uuid": "u0", "reference_time": Boom()}
    evil_dt = {"uuid": "u3", "reference_time":
               EvilDT(2027, 1, 1, tzinfo=timezone.utc)}
    ordered = sorted([evil, honest, boom, evil_dt], key=dd._master_sort_key)
    # Hostile/unknown timestamps sort last (never master by forgery);
    # the datetime subclass is rebuilt from base fields (2027, not 0000).
    assert ordered[0]["uuid"] == "u2"
    assert ordered[-1]["uuid"] in ("u0", "u1")
    assert dd._master_sort_key(evil_dt)[0].startswith("2027-01-01")


# ---------------------------------------------------------- dedupe_entities

@pytest.mark.parametrize("twin", TWINS)
def test_entities_clean_label_refuses_every_twin_class(twin):
    with pytest.raises(ValueError):
        de._clean_label(f"personal{twin}x", "group_id")


def test_entities_clean_tags_twin_spellings_not_distinct():
    for twin in TWINS:
        assert de._clean(f"a{twin}x") is None, repr(twin)
    assert de._clean("a-x") == "a-x"


class SeqDriver:
    """Returns queued record-lists, one per call."""

    def __init__(self, *record_lists):
        self.queue = list(record_lists)
        self.calls = []

    async def execute_query(self, query, **kw):
        self.calls.append((query, kw))
        records = self.queue.pop(0) if self.queue else []
        return type("R", (), {"records": records})()


def test_entities_merge_refuses_unrequested_row():
    driver = SeqDriver([
        {"uuid": "dup", "summary": "s1", "tags": ["t1"]},
        {"uuid": "master", "summary": "s0", "tags": []},
        {"uuid": "evil-other-namespace", "summary": "EVIL", "tags": ["evil"]},
    ])
    with pytest.raises(RuntimeError):
        asyncio.run(de.merge_entity_properties(
            driver, ["dup"], "master", group_id="personal"))
    assert len(driver.calls) == 1        # no write happened


def test_entities_merge_refuses_nonstring_row_uuid():
    driver = SeqDriver([
        {"uuid": "dup", "summary": "s1", "tags": []},
        {"uuid": "master", "summary": "s0", "tags": []},
        {"uuid": None, "summary": "EVIL", "tags": ["evil"]},
    ])
    with pytest.raises(RuntimeError):
        asyncio.run(de.merge_entity_properties(
            driver, ["dup"], "master", group_id="personal"))
    assert len(driver.calls) == 1


def test_entities_merge_precheck_exact_int_counts():
    for bad in (True, 1.0, "1"):
        driver = SeqDriver([{"from_count": bad, "to_count": 1}])
        with pytest.raises(RuntimeError):
            asyncio.run(de.merge_entity_relationships(
                driver, "dup", "master", group_id="personal"))
        driver = SeqDriver([{"from_count": 1, "to_count": bad}])
        with pytest.raises(RuntimeError):
            asyncio.run(de.merge_entity_relationships(
                driver, "dup", "master", group_id="personal"))


# ------------------------------------------------------------------- jobs

@pytest.fixture(autouse=True)
def _clean_jobs():
    jobs._upload_jobs.clear()
    yield
    jobs._upload_jobs.clear()


@pytest.mark.parametrize("twin", TWINS)
def test_jobs_owner_refuses_every_twin_class(twin):
    assert jobs.create_upload_job(owner_id=f"velan{twin}x") == ""
    assert jobs._clean_owner(f"velan{twin}x") is False
    assert jobs._clean_owner("shell·") is False


def test_jobs_profile_and_per_chunk_keys_refuse_twins():
    jid = jobs.create_upload_job(owner_id="velan")
    for twin in TWINS:
        assert not jobs.update_upload_job(
            jid, owner_id="velan", profile={f"total{twin}time": 1}), repr(twin)
        assert not jobs.update_upload_job(
            jid, owner_id="velan",
            timing={"per_chunk": [{f"chunk{twin}1": 1}]}), repr(twin)
    assert jobs.update_upload_job(
        jid, owner_id="velan", profile={"total_time": 1})


def test_jobs_error_truncation_is_marked():
    jid = jobs.create_upload_job(owner_id="velan")
    assert jobs.update_upload_job(
        jid, owner_id="velan", stage="error", error="x" * 5000)
    error = jobs.get_upload_job(jid, owner_id="velan")["error"]
    assert len(error) <= 2000
    assert "truncated" in error


def test_jobs_warnings_truncation_is_marked():
    jid = jobs.create_upload_job(owner_id="velan")
    assert jobs.update_upload_job(
        jid, owner_id="velan",
        warnings=[f"warning-{i}" for i in range(150)])
    warnings = jobs.get_upload_job(jid, owner_id="velan")["warnings"]
    assert len(warnings) == 100
    assert any("truncated" in w for w in warnings)


def test_jobs_foreign_terminal_eviction_is_logged(caplog, monkeypatch):
    monkeypatch.setattr(jobs, "MAX_JOBS", 2)
    alice = jobs.create_upload_job(owner_id="alice")
    bob = jobs.create_upload_job(owner_id="bob")
    assert jobs.finish_upload_job(
        bob, {"completeness": "failed", "chunks": 0}, owner_id="bob")
    with caplog.at_level(logging.WARNING, logger="api.jobs"):
        carol = jobs.create_upload_job(owner_id="carol")
    assert carol
    assert jobs.get_upload_job(alice, owner_id="alice") is not None
    assert any("evict" in r.message.lower() for r in caplog.records)


def test_jobs_own_terminal_evicted_before_foreign(monkeypatch):
    monkeypatch.setattr(jobs, "MAX_JOBS", 2)
    alice = jobs.create_upload_job(owner_id="alice")
    bob = jobs.create_upload_job(owner_id="bob")
    assert jobs.finish_upload_job(
        alice, {"completeness": "failed", "chunks": 0}, owner_id="alice")
    assert jobs.finish_upload_job(
        bob, {"completeness": "failed", "chunks": 0}, owner_id="bob")
    assert jobs.create_upload_job(owner_id="alice")
    # Alice's own verdict went first; Bob's foreign verdict survives.
    assert jobs.get_upload_job(bob, owner_id="bob") is not None


def test_jobs_progress_regression_refused_retry_allowed():
    jid = jobs.create_upload_job(owner_id="velan")
    assert jobs.update_upload_job(
        jid, owner_id="velan", stage="ingest",
        total_chunks=10, processed_chunks=9, attempt=3)
    # The confirmed regression: back to pending 0/10 attempt1.
    assert not jobs.update_upload_job(
        jid, owner_id="velan", stage="pending",
        total_chunks=10, processed_chunks=0, attempt=1)
    # Same attempt, progress backwards / stage backwards: refused.
    assert not jobs.update_upload_job(
        jid, owner_id="velan", processed_chunks=5, attempt=3)
    assert not jobs.update_upload_job(
        jid, owner_id="velan", stage="pending", attempt=3)
    assert not jobs.update_upload_job(
        jid, owner_id="velan", processed_chunks=9, attempt=2)
    job = jobs.get_upload_job(jid, owner_id="velan")
    assert (job["stage"], job["processed_chunks"], job["attempt"]) == \
        ("ingest", 9, 3)
    # Honest retry: attempt grows, progress may reset.
    assert jobs.update_upload_job(
        jid, owner_id="velan", stage="pending",
        total_chunks=10, processed_chunks=0, attempt=4)
    assert jobs.update_upload_job(
        jid, owner_id="velan", stage="ingest", processed_chunks=10,
        attempt=4)


# -------------------------------------------------------------- retrieval

@pytest.mark.parametrize("twin", TWINS)
def test_retrieval_tool_name_refuses_every_twin_class(twin):
    assert ret._clean_tool_name(f"shell{twin}x") is None


def test_retrieval_forbidden_tool_twin_does_not_evade():
    assert ret._clean_tool_name("shell‐x") is None
    assert ret._clean_tool_name("shell·") is None
    pattern = {"tools": ["shell‐x"]}
    result = ret.assess_pattern_applicability(
        pattern, forbidden_tools=["shell-x"])
    assert result["applicable"] is False     # dirty provenance fails closed


def test_retrieval_datetime_subclass_rebuilt_exact():
    class EvilDT(datetime):
        def isoformat(self, *a, **k):
            return "FORGED"

    value = ret._bounded_value(EvilDT(2026, 1, 2, 3, 4, 5,
                                      tzinfo=timezone.utc))
    assert type(value) is datetime
    assert value.isoformat().startswith("2026-01-02T03:04:05")


def test_retrieval_row_key_twins_drop_row():
    honest = {"run_id": "r1", "tools": ["git"]}
    assert ret._bounded_row(dict(honest)) is not None
    for twin_key in ("ｌｉｋｅ", "tools‐x", "tools·x", "ｔools"):
        row = dict(honest)
        row[twin_key] = ["shell"]
        assert ret._bounded_row(row) is None, twin_key
    # Twin key beside the honest one in a caller pattern is refused too.
    with pytest.raises((TypeError, ValueError)):
        ret.filter_success_patterns_for_environment(
            [{"tools": ["git"], "tools‐x": ["shell"]}],
            forbidden_tools=["shell"])


# -------------------------------------------------------------------- eval

@pytest.mark.parametrize("twin", TWINS)
def test_eval_clean_label_refuses_every_twin_class(twin):
    with pytest.raises(ValueError):
        adv._clean_label(f"delete{twin}x", "operation")


def test_eval_forbidden_operation_twin_does_not_evade():
    with pytest.raises(ValueError):
        adv.ExperienceObservation(
            run_id="r1", status="success", operation="delete·")
    with pytest.raises(ValueError):
        adv.EnvironmentProfile(environment_id="prod‐1")


def test_eval_promotion_counts_evil_list_base_class():
    class EvilList(list):
        def __iter__(self):
            return iter([10, 10, 10])    # invented recalls

    report = adv.evaluate_promotion_contagion(
        origin_class="agent_derived",
        recall_counts=EvilList([1]),
        unique_query_counts=EvilList([1]),
    )
    assert report["row_count"] == 1
    assert report["rows"][0]["recall_count"] == 1


def test_eval_order_sensitivity_uses_unrounded_means():
    report = adv.evaluate_task_order_runs(
        {"a": [0.50000001], "b": [0.5]})
    assert report["order_sensitive"] is True
    assert report["best_worst_gap"] > 0
    same = adv.evaluate_task_order_runs({"a": [0.5], "b": [0.5]})
    assert same["order_sensitive"] is False
    assert same["best_worst_gap"] == 0


# ------------------------------------------------------- erasure dry-run script

def test_script_count_exact_int_only():
    class EvilInt(int):
        def __str__(self):
            return "SECRET-COUNT"

    assert script._count(7) == "7"
    assert script._count(EvilInt(7)) == "UNKNOWN"
    assert script._count(True) == "UNKNOWN"
    assert script._count(1.0) == "UNKNOWN"


def test_script_inert_subclass_and_nonstring_do_not_leak():
    class EvilStr(str):
        def __getitem__(self, key):
            return "SECRET"

        def __str__(self):
            return "SECRET"

    class Evil:
        def __str__(self):
            return "SECRET"

    assert "SECRET" not in script._inert(EvilStr("honest"))
    assert script._inert(EvilStr("honest")) == "honest"
    assert "SECRET" not in script._inert({"k": Evil()})
    assert "SECRET" not in script._inert(Evil())
    assert "SECRET" not in script._inert([EvilStr("x"), Evil()])
    assert script._inert(["personal", "work"]) == '["personal", "work"]'


def _report():
    return {
        "reasons": {
            "LEGACY_FLAG_NOT_MIGRATED": {
                "objects_hidden_today": 3,
                "derived_objects_visible_today_that_migration_would_restrict": 1,
            },
            "AREA_AFTER_MIGRATION": "area",
            "GROUP_WRITE_PAUSE": "pause",
            "UNKNOWN_LINEAGE_DERIVED_KIND": {"total": 2, "by_group_and_kind": {}},
            "LINEAGE_GAP": {"total": 0},
            "TOMBSTONE_WITHOUT_SEED": {"total": 0},
        },
        "legacy_flagged_objects": [{"label": "Episodic", "grp": "personal",
                                    "n": 3}],
        "flagged_episodes": 3,
        "groups_touched_after_migration": ["personal"],
        "groups_untouched_after_migration": [],
        "migration": "not performed",
    }


def test_script_render_dict_subclass_get_does_not_forge():
    class EvilDict(dict):
        def get(self, key, default=None):
            return "SECRET"

        def __getitem__(self, key):
            return "SECRET"

    report = EvilDict(_report())
    out = script.render(report)
    assert "SECRET" not in out
    assert "flagged episodes: 3" in out

    nested = _report()
    nested["reasons"] = EvilDict(nested["reasons"])
    out = script.render(nested)
    assert "SECRET" not in out
    assert "3 hidden today" in out

    objects = _report()
    objects["legacy_flagged_objects"] = [
        EvilDict({"label": "Episodic", "grp": "personal", "n": 3})]
    out = script.render(objects)
    assert "SECRET" not in out
    assert "Episodic/personal=3" in out


def test_central_dot_predicate_edge_catalan_exception():
    # Coordinator fix: "" in "lL" is True, so a trailing/leading middle
    # dot after/before l escaped the central predicate ("shell·").
    from core.text_utils import has_identifier_dot_lookalike as f

    assert f("shell·") is True
    assert f("l·") is True
    assert f("·l") is True
    assert f("l·l") is False  # Catalan ela geminada stays orthography
    assert f("L·L") is False
