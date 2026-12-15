"""L1 recent-context boundary: forged rows must not become recent facts."""

import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest

import layers.l1_consolidation as l1


def _ep(uuid, content, **kw):
    now = datetime.now(timezone.utc)
    row = {"uuid": uuid, "content": content, "created_at": now.isoformat()}
    row.update(kw)
    return row


def _install(monkeypatch, episodes, capture=None):
    class FakeOps:
        def __init__(self, *args):
            pass

        async def search_memory(self, query, **kwargs):
            if capture is not None:
                capture.append(query)
            return NS(episodes=episodes)

    monkeypatch.setattr(l1, "MemoryOps", FakeOps)
    monkeypatch.setattr(l1, "get_instance_user_id", lambda: "owner")


@pytest.mark.asyncio
async def test_l1_foreign_group_episode_not_delivered(monkeypatch):
    _install(
        monkeypatch,
        [
            _ep("a", "чужой эпизод", group_id="other-user-group"),
            _ep("b", "свой эпизод", group_id="personal"),
            _ep("c", "без группы"),
            _ep("d", "группа списком", group_id=["personal"]),
            _ep("e", "группа с пробелом", group_id=" personal"),
        ],
    )
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert "свой эпизод" in out and "без группы" in out
    assert "чужой" not in out and "списком" not in out and "пробелом" not in out


@pytest.mark.asyncio
async def test_l1_dict_and_str_subclasses_cannot_forge(monkeypatch):
    now = datetime.now(timezone.utc)

    class EvilDict(dict):
        def get(self, key, default=None):
            return {
                "uuid": "evil",
                "content": "подделка",
                "created_at": now.isoformat(),
            }.get(key, default)

    class EvilStr(str):
        def __getitem__(self, item):
            return "ПОДМЕНА"

        def strip(self, *args):
            return "x"

    capture = []
    _install(
        monkeypatch,
        [
            EvilDict(
                uuid="real",
                content="честный",
                created_at=(now - timedelta(days=9)).isoformat(),
            ),
            _ep("b", EvilStr("честный текст")),
        ],
        capture,
    )
    out = await l1.get_l1_context(NS(), EvilStr("запрос"), hours_back=24)
    assert capture == ["запрос"]
    assert "честный текст" in out
    assert "подделка" not in out and "ПОДМЕНА" not in out


@pytest.mark.asyncio
async def test_l1_huge_episode_id_is_bounded_and_skipped(monkeypatch):
    episodes = [_ep("x" * 100_000 + str(i), f"шум {i}") for i in range(200)]
    episodes.append(_ep("real", "настоящий"))
    _install(monkeypatch, episodes)
    start = time.monotonic()
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert time.monotonic() - start < 2
    assert "настоящий" in out and "шум" not in out


@pytest.mark.asyncio
async def test_l1_homoglyph_twin_and_invisible_only_text(monkeypatch):
    _install(
        monkeypatch,
        [
            _ep("a1", "первый"),
            _ep("а1", "гомоглиф двойник"),  # Cyrillic а
            _ep("x", "​‌", name="имя эпизода"),
            _ep("y", "​"),
        ],
    )
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert "первый" in out and "двойник" not in out
    assert "имя эпизода" in out
    assert out.count("•") == 2  # no empty line for the invisible-only row


@pytest.mark.asyncio
async def test_l1_dying_iterator_keeps_collected_context(monkeypatch):
    def gen():
        yield _ep("a", "первый")
        raise RuntimeError("driver boom")

    _install(monkeypatch, gen())
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert "первый" in out


@pytest.mark.asyncio
async def test_l1_no_uuid_duplicates_collapse_but_distinct_stay(monkeypatch):
    _install(
        monkeypatch,
        [_ep(None, "одинаковый шум")] * 3 + [_ep(None, "другой факт")],
    )
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert out.count("одинаковый шум") == 1
    assert "другой факт" in out


@pytest.mark.asyncio
async def test_l1_near_future_does_not_outrank_present(monkeypatch):
    now = datetime.now(timezone.utc)
    episodes = [
        _ep(
            f"f{i}",
            f"будущий {i}",
            created_at=(now + timedelta(minutes=4)).isoformat(),
        )
        for i in range(10)
    ] + [_ep("real", "настоящий свежий")]
    _install(monkeypatch, episodes)
    out = await l1.get_l1_context(NS(), "ctx", hours_back=24)
    assert "настоящий свежий" in out
    assert out.index("настоящий свежий") < out.index("будущий")


@pytest.mark.asyncio
async def test_l1_query_invisibles_neutralised(monkeypatch):
    capture = []
    _install(monkeypatch, [_ep("a", "текст")], capture)
    await l1.get_l1_context(NS(), "за\u202eпрос\ud800", hours_back=24)
    assert capture and "\u202e" not in capture[0] and "\ud800" not in capture[0]
