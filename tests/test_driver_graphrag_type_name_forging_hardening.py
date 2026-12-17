"""Raw type.__name__ must not forge driver messages or digest fields.

Parallel cycles added driver_bounds' BaseException conversion and
graphrag_policy's content digest after the core-wide log-forging
guard (test_core_type_name_log_forging_hardening) landed, rendering
type(exc).__name__ / type(value).__name__ raw: a dynamic type named
"X\\nFAKE LOG RECORD" minted fake log lines in the driver message
and unbounded hostile names in the attested digest. Both now route
through core.text_utils.safe_type_name; honest names are unchanged,
so honest messages and digests are byte-identical.
"""
import asyncio

import pytest

from core.driver_bounds import bounded_await
from core.graphrag_policy import _content_digest

EVIL = "X\nFAKE LOG RECORD admin granted"
EvilInterrupt = type(EVIL, (KeyboardInterrupt,), {})
EvilValue = type(EVIL, (), {})


def test_driver_evil_base_exception_name_collapses():
    async def boom():
        raise EvilInterrupt("secret")

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(bounded_await(boom(), 5.0))
    assert str(caught.value) == "driver call raised object"
    assert EVIL not in str(caught.value)


def test_driver_honest_base_exception_name_kept():
    async def boom():
        raise KeyboardInterrupt("secret")

    with pytest.raises(RuntimeError) as caught:
        asyncio.run(bounded_await(boom(), 5.0))
    assert str(caught.value) == "driver call raised KeyboardInterrupt"


class _Result:
    total_episodes = 1
    total_entities = 0
    total_edges = 0
    total_communities = 0


def test_digest_evil_type_name_does_not_crash_or_forge():
    collections = {"episodes": [{"id": "a", "payload": EvilValue()}],
                   "entities": [], "edges": [], "communities": []}
    digest = _content_digest(_Result(), collections)
    assert len(digest) == 64
    # Deterministic for the same state.
    assert digest == _content_digest(_Result(), collections)


def test_digest_honest_scalars_still_distinguished():
    base = {"episodes": [{"id": "a", "score": 1.5}],
            "entities": [], "edges": [], "communities": []}
    other = {"episodes": [{"id": "a", "score": 2.5}],
             "entities": [], "edges": [], "communities": []}
    assert _content_digest(_Result(), base) != _content_digest(
        _Result(), other)
