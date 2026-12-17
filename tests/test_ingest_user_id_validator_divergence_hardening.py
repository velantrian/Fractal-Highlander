"""Ingest boundary vs finalize validator divergence (2026-12-16 probe).

knowledge._clean_label accepted user_id "own er" / "a/b" / "a[b]",
but ingest_atomicity._clean_id refuses them in finalize -- after
add_episode already wrote the episode, leaving an orphan without
origin/fingerprint/authorship and a reconciliation claim. The
boundary must refuse exactly what finalize would, before any claim
or Graphiti call. MemoryOps._clean_id also NFKC-folded a fullwidth
twin onto the real owner identity instead of refusing it.
"""
import asyncio

import pytest

from core.memory_ops import MemoryOps
from knowledge.ingest import ingest_text_document, remember_text


class FakeGraphiti:
    def __init__(self):
        self.add_episode_calls = 0

    async def add_episode(self, **kwargs):
        self.add_episode_calls += 1
        raise AssertionError("add_episode must not be reached")


@pytest.mark.parametrize("user_id", ["own er", "a/b", "a[b]", "a\\b",
                                     "a]b", "own\ter"])
def test_ingest_refuses_finalize_rejected_user_id_before_write(user_id):
    fake = FakeGraphiti()
    with pytest.raises(ValueError):
        asyncio.run(ingest_text_document(
            fake, "a perfectly ordinary fact", user_id=user_id,
            group_id="personal"))
    assert fake.add_episode_calls == 0


@pytest.mark.parametrize("user_id", ["own er", "a/b", "a[b]"])
def test_remember_refuses_finalize_rejected_user_id_before_write(user_id):
    fake = FakeGraphiti()
    with pytest.raises(ValueError):
        asyncio.run(remember_text(fake, "a perfectly ordinary fact",
                                  user_id=user_id))
    assert fake.add_episode_calls == 0


@pytest.mark.parametrize("group_id", ["my group", "a/b", "a[b]"])
def test_ingest_refuses_finalize_rejected_group_id_before_write(group_id):
    fake = FakeGraphiti()
    with pytest.raises(ValueError):
        asyncio.run(ingest_text_document(
            fake, "a perfectly ordinary fact", user_id="velan",
            group_id=group_id))
    assert fake.add_episode_calls == 0


def test_memory_ops_refuses_fullwidth_owner_twin():
    with pytest.raises(ValueError):
        MemoryOps(object(), "ｏｗｎｅｒ")


def test_memory_ops_padding_is_documented_cleaning():
    # Outer strip is the documented cleaning everywhere; the twin
    # that must refuse is the NFKC/fullwidth fold above.
    assert MemoryOps(object(), " owner ").user_id == "owner"


def test_memory_ops_honest_owner_still_legal():
    assert MemoryOps(object(), "velan").user_id == "velan"
    assert MemoryOps(object(), "Велан").user_id == "Велан"
