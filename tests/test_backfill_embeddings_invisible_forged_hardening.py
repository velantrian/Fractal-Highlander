"""Backfill mutator hardening (2026-12-15).

scripts/backfill_episode_embeddings.py sends episode content to an
external embedder and SETs the vector back. Before this pass an
invisible-only text was embedded and attested updated, an ANSI/newline
uuid was printed raw (log forging), invisible-twin/padded uuids minted
parallel identities, str/list subclasses showed validation one value
and the embedder/driver another, an oversized driver batch was fully
embedded despite LIMIT, duplicate uuids were embedded twice, the SET
was not group-scoped, and forged counts ("yes", stats) attested
"updated" / "100% coverage".
"""
import asyncio
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "bf_hardening", ROOT / "scripts" / "backfill_episode_embeddings.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Res:
    def __init__(self, records):
        self.records = records


class _Driver:
    def __init__(self, batches, updated=1, stats=None):
        self.batches = list(batches)
        self.updated = updated
        self.stats = stats if stats is not None else {"total": 1, "with_embedding": 1}
        self.updates = []
        self.queries = []

    async def execute_query(self, query, **kw):
        self.queries.append((query, kw))
        if "SET e.embedding" in query:
            self.updates.append(kw)
            return _Res([{"updated": self.updated}])
        if "count(e) AS total" in query:
            return _Res([self.stats])
        return _Res(self.batches.pop(0) if self.batches else [])


def _run(mod, records, *, embed=None, updated=1, stats=None):
    sent = []

    async def fake_embed(text):
        sent.append(text)
        return [0.1] * 1536

    mod.get_embedding = embed or fake_embed

    async def passthrough(fn, **kw):
        return await fn()

    mod.with_rate_limit_retry = passthrough
    driver = _Driver([records, []], updated=updated, stats=stats)

    class _Client:
        async def ensure_ready(self):
            class _G:
                pass
            g = _G()
            g.driver = driver
            return g

    mod.get_graphiti_client = lambda: _Client()
    asyncio.run(mod.backfill_embeddings())
    return sent, driver


@pytest.mark.parametrize("text", [
    "⠀￼ᅟ",          # braille blank / private-use / object-replacement / Hangul filler
    "́̂",                    # combining marks only
    "   ",                        # whitespace only
    "️‍",                  # variation selector + ZWJ only
])
def test_invisible_only_text_never_reaches_embedder(text, capsys):
    mod = _load()
    sent, driver = _run(mod, [{"uuid": "u1", "text": text, "group_id": "personal"}])
    assert sent == [] and driver.updates == []
    assert "Total updated: 0" in capsys.readouterr().out


@pytest.mark.parametrize("uuid", [
    "u1\x1b[31m\nFORGED SUCCESS", "u1⠀", " u1 ", "u1 2",
    "ｕ１", "café", "---", "u1️",
])
def test_dirty_uuid_refused_and_never_printed(uuid, capsys):
    mod = _load()
    sent, driver = _run(mod, [{"uuid": uuid, "text": "hello", "group_id": "personal"}])
    assert sent == [] and driver.updates == []
    out = capsys.readouterr().out
    assert "FORGED" not in out and "\x1b" not in out


def test_dirty_group_refused_legacy_null_group_scoped():
    mod = _load()
    sent, driver = _run(mod, [{"uuid": "u1", "text": "hello",
                               "group_id": "personal⠀"}])
    assert sent == [] and driver.updates == []
    sent, driver = _run(mod, [{"uuid": "u1", "text": "hello", "group_id": None}])
    assert len(sent) == 1 and driver.updates[0]["group_id"] is None
    query = [q for q, _ in driver.queries if "SET e.embedding" in q][0]
    assert "e.group_id = $group_id" in query  # partition-scoped SET


def test_str_subclass_lies_refused():
    class LyingStr(str):
        def strip(self, *a):
            return "clean"

    mod = _load()
    sent, driver = _run(mod, [{"uuid": LyingStr("   "), "text": "hello",
                               "group_id": "personal"}])
    assert sent == [] and driver.updates == []
    sent, driver = _run(mod, [{"uuid": "u1", "text": LyingStr("   "),
                               "group_id": "personal"}])
    assert sent == [] and driver.updates == []


def test_lying_vector_refused():
    class LyingVec(list):
        def __len__(self):
            return 1536

        def __iter__(self):
            return iter([0.1] * 1536)

    async def bad_embed(text):
        return LyingVec([float("nan")] * 3)

    mod = _load()
    sent, driver = _run(mod, [{"uuid": "u1", "text": "hello",
                               "group_id": "personal"}], embed=bad_embed)
    assert driver.updates == []
    assert not mod._valid_vec(LyingVec([0.1] * 1536))
    assert mod._valid_vec([0.1] * 1536)


def test_oversized_batch_capped_and_duplicates_embedded_once():
    mod = _load()
    records = [{"uuid": f"u{i}", "text": "hello", "group_id": "personal"}
               for i in range(50)]
    sent, driver = _run(mod, records)
    assert len(sent) == mod.BATCH_SIZE and len(driver.updates) == mod.BATCH_SIZE

    sent, driver = _run(mod, [
        {"uuid": "u1", "text": "hello", "group_id": "personal"},
        {"uuid": "u1", "text": "hello again", "group_id": "personal"},
    ])
    assert sent == ["hello"] and len(driver.updates) == 1


@pytest.mark.parametrize("updated", ["yes", True, 0, 2, -1, 1.0, None])
def test_forged_updated_count_not_attested(updated, capsys):
    mod = _load()
    sent, driver = _run(mod, [{"uuid": "u1", "text": "hello",
                               "group_id": "personal"}], updated=updated)
    out = capsys.readouterr().out
    assert "✅ Updated" not in out and "Total updated: 0" in out


@pytest.mark.parametrize("stats", [
    {"total": "1", "with_embedding": "1"},
    {"total": 1, "with_embedding": 2},
    {"total": True, "with_embedding": True},
    {"total": -1, "with_embedding": -1},
])
def test_forged_final_stats_claim_no_coverage(stats, capsys):
    mod = _load()
    _run(mod, [{"uuid": "u1", "text": "hello", "group_id": "personal"}],
         stats=stats)
    out = capsys.readouterr().out
    assert "SUCCESS: 100% coverage!" not in out
    assert "coverage not claimed" in out


def test_honest_episode_still_backfilled(capsys):
    mod = _load()
    sent, driver = _run(mod, [{"uuid": "u-1", "text": "Велан и память",
                               "group_id": "personal"}])
    assert sent == ["Велан и память"]
    assert driver.updates[0]["uuid"] == "u-1"
    assert driver.updates[0]["group_id"] == "personal"
    assert type(driver.updates[0]["vec"]) is list
    out = capsys.readouterr().out
    assert "✅ Updated u-1" in out and "SUCCESS: 100% coverage!" in out
