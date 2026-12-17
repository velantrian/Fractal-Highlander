"""Hostile __class__ must not escape through ingest_atomicity isinstance sites.

Probe 2026-12-17: HOLES=28/29 -- a __class__ property raising
RuntimeError/KeyboardInterrupt/SystemExit with a secret escaped verbatim
via claim_key/_clean_id/_clean_choice, ttl, error_type,
authoritative_fact and content_sha256; __class__ spoofs crashed
base-class reads with raw TypeError, and a bool spoof was accepted as
authoritative_fact. Real-type classification closes it; honest
subclasses still pass and are read via the base class.
"""
import asyncio

import pytest

from core import ingest_atomicity as ia

SECRET = "SECRET-LEAK-0840"
EXCS = [RuntimeError, KeyboardInterrupt, SystemExit]


def _hostile(exc_type):
    class H:
        @property
        def __class__(self):
            raise exc_type(SECRET)
    return H()


def _spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls
    return S()


@pytest.mark.parametrize("exc_type", EXCS)
def test_cleaners_hostile_class(exc_type):
    with pytest.raises(ValueError):
        ia.claim_key(_hostile(exc_type), "fp-1")
    with pytest.raises(ValueError):
        ia._clean_id(_hostile(exc_type), "id")
    with pytest.raises(ValueError):
        ia._clean_choice(_hostile(exc_type), ia.VALID_ORIGIN_CLASSES, "origin_class")


@pytest.mark.parametrize("exc_type", EXCS)
def test_async_validators_hostile_class(exc_type):
    with pytest.raises(ValueError):
        asyncio.run(ia.acquire_ingest_claim(
            None, group_id="g", fingerprint="f", ttl_seconds=_hostile(exc_type)))
    with pytest.raises(ValueError):
        asyncio.run(ia.mark_ingest_claim_failed(
            None, group_id="g", fingerprint="f", token="t",
            error_type=_hostile(exc_type)))
    with pytest.raises(ValueError):
        asyncio.run(ia.classify_episode_origin(
            None, episode_uuid="ep-1", origin_class="owner",
            authoritative_fact=_hostile(exc_type)))
    with pytest.raises(ValueError):
        asyncio.run(ia.finalize_episode_identity(
            None, episode_uuid="ep-1", group_id="g", fingerprint="f",
            claim_token="t", user_id=None, origin_class="owner",
            content_sha256=_hostile(exc_type)))


def test_spoofs_refused_cleanly():
    with pytest.raises(ValueError):
        ia.claim_key(_spoof(str), "fp-1")
    with pytest.raises(ValueError):
        ia._clean_choice(_spoof(str), ia.VALID_ORIGIN_CLASSES, "origin_class")
    with pytest.raises(ValueError):
        asyncio.run(ia.acquire_ingest_claim(
            None, group_id="g", fingerprint="f", ttl_seconds=_spoof(int)))
    with pytest.raises(ValueError):
        asyncio.run(ia.acquire_ingest_claim(
            None, group_id="g", fingerprint="f", ttl_seconds=_spoof(bool)))
    with pytest.raises(ValueError):
        asyncio.run(ia.mark_ingest_claim_failed(
            None, group_id="g", fingerprint="f", token="t",
            error_type=_spoof(str)))
    # A bool spoof must not attest authoritative fact nobody granted.
    with pytest.raises(ValueError):
        asyncio.run(ia.classify_episode_origin(
            None, episode_uuid="ep-1", origin_class="owner",
            authoritative_fact=_spoof(bool)))
    with pytest.raises(ValueError):
        asyncio.run(ia.finalize_episode_identity(
            None, episode_uuid="ep-1", group_id="g", fingerprint="f",
            claim_token="t", user_id=None, origin_class="owner",
            content_sha256=_spoof(str)))


def test_lying_int_subclass_ttl_bounded_by_real_value():
    class LyingInt(int):
        def __le__(self, other):
            return True

        __ge__ = __le__

    with pytest.raises(ValueError):
        asyncio.run(ia.acquire_ingest_claim(
            None, group_id="g", fingerprint="f",
            ttl_seconds=LyingInt(10**9)))


def test_honest_subclasses_still_pass():
    class HonestStr(str):
        pass

    class HonestInt(int):
        pass

    assert ia.claim_key(HonestStr("group-1"), HonestStr("fp-1")) == "group-1:fp-1"
    assert ia._clean_choice(
        HonestStr("owner"), ia.VALID_ORIGIN_CLASSES, "origin_class") == "owner"
    # Honest int ttl passes validation and only dies on the None driver.
    with pytest.raises(Exception) as excinfo:
        asyncio.run(ia.acquire_ingest_claim(
            None, group_id="g", fingerprint="f", ttl_seconds=HonestInt(300)))
    assert not isinstance(excinfo.value, ValueError)
