"""Visual-twin identity in erasure_guard (probed 2026-12-16).

Exact keys let candidates l1/I1, O0/00, ace/all-Cyrillic асе,
log1/logl both admit as two sources and twin uuids both enter the
previous-episode window; token_hashes folded no homoglyphs, so a
derived copy respelling the erased word (sеcretword, passw0rd,
10gin) shared no hash with the erased spelling. Same skeleton
registries as Observer/access_gate/config/gateway; stored ids stay
verbatim, matching stays exact, a lone twin-shaped id still works.
"""
import asyncio
import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core.erasure_guard import (
    admit_search_candidates, live_previous_episode_uuids, token_hashes)

TWIN_PAIRS = [
    ("l1", "I1"), ("O0", "00"), ("log1", "logl"),
    ("data_o", "data_0"), ("ace", "асе"), ("e1", "е1"),
    ("Ox", "Ох"), ("B1", "В1"), ("H1", "Н1"), ("T1", "Т1"),
    ("H1", "Η1"), ("M1", "Μ1"), ("N1", "Ν1"), ("Z1", "Ζ1"),
    ("Ep1", "ep1"),
]


def _admit(cands):
    records = [{"kind": c["type"], "uuid": c["uuid"],
                "group_id": c["group_id"], "primary": True}
               for c in cands]
    graphiti = SimpleNamespace(driver=SimpleNamespace(
        execute_query=AsyncMock(
            return_value=SimpleNamespace(records=records))))
    return asyncio.run(admit_search_candidates(graphiti, cands))


@pytest.mark.parametrize("a,b", TWIN_PAIRS)
def test_admit_twin_candidates_neither_admitted(a, b):
    cands = [{"type": "episode", "uuid": a, "group_id": "knowledge"},
             {"type": "episode", "uuid": b, "group_id": "knowledge"}]
    assert _admit(cands) == set()


@pytest.mark.parametrize("a,b", TWIN_PAIRS[:6])
def test_admit_twin_groups_neither_admitted(a, b):
    cands = [{"type": "episode", "uuid": "ep1", "group_id": a},
             {"type": "episode", "uuid": "ep1", "group_id": b}]
    assert _admit(cands) == set()


def test_admit_singleton_twin_shaped_and_exact_repeat_still_admit():
    one = [{"type": "episode", "uuid": "l1", "group_id": "knowledge"}]
    assert _admit(one) == {("episode", "l1", "knowledge")}
    assert _admit(one + [dict(one[0])]) == {
        ("episode", "l1", "knowledge")}
    distinct = [
        {"type": "episode", "uuid": "s5x", "group_id": "knowledge"},
        {"type": "episode", "uuid": "z2x", "group_id": "knowledge"},
        {"type": "episode", "uuid": "b8x", "group_id": "knowledge"},
    ]
    assert len(_admit(distinct)) == 3  # S/5, Z/2, B/8 stay distinct


@pytest.mark.parametrize("a,b", TWIN_PAIRS)
def test_previous_window_twin_uuids_refused(a, b):
    calls = [SimpleNamespace(records=[{"n": 1}]),
             SimpleNamespace(records=[{"uuid": a}, {"uuid": b}])]
    graphiti = SimpleNamespace(driver=SimpleNamespace(
        execute_query=AsyncMock(side_effect=calls)))
    with pytest.raises(RuntimeError, match="previous episode window"):
        asyncio.run(live_previous_episode_uuids(
            graphiti, "knowledge", None))


def _share(erased, copy):
    return bool(set(token_hashes(erased)) & set(token_hashes(copy)))


@pytest.mark.parametrize("erased,copy", [
    ("secretword", "sеcretword"),    # Cyrillic е
    ("secretword", "sεcretword"),    # Greek ε
    ("exposure", "ехposure"),        # Cyrillic ех
    ("hello", "Ηello"),              # Greek capital Eta = H
    ("password", "passw0rd"),        # 0 for o
    ("login", "10gin"),              # 1/0 for l/o
    ("login", "log1n"),              # 1 for i
    ("10gin", "login"),              # twin erased, plain copy
])
def test_token_hashes_twin_spelling_shares(erased, copy):
    assert _share(erased, copy)


def test_token_hashes_plain_text_unchanged():
    # Stored tombstones keep matching: plain Latin/Cyrillic hashes
    # exactly as before the skeleton variant existed.
    expected = sorted(
        hashlib.sha256(t.encode()).hexdigest()[:16]
        for t in {"zorblax-alpha", "zorblax", "alpha", "vault"})
    assert token_hashes("ZORBLAX-ALPHA vault") == expected
    assert token_hashes("hello world") == sorted(
        hashlib.sha256(t.encode()).hexdigest()[:16]
        for t in {"hello", "world"})
    assert token_hashes("приветствие") == [
        hashlib.sha256("приветствие".encode()).hexdigest()[:16]]
