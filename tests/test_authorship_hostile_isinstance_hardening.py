"""Hardening: hostile __class__ vs authorship record gate (2026-12-17).

isinstance(record, dict) consulted __class__, so a hostile property
raising KeyboardInterrupt/SystemExit/custom BaseException escaped
verbatim with its secret, and a __class__=dict spoof crashed dict.get
with a raw TypeError instead of the clean malformed-attestation
refusal (probe HOLES=5/10 x2). Classification is by real type now;
real dict subclasses still read through the base class, honest
attestation still attaches.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from core import authorship

SECRET = "SECRET-PROBE-VALUE"


class _Custom(BaseException):
    pass


def _attach(monkeypatch, record):
    driver = SimpleNamespace(execute_query=AsyncMock(
        return_value=SimpleNamespace(records=[record])))
    client = SimpleNamespace(ensure_ready=AsyncMock(
        return_value=SimpleNamespace(driver=driver)))
    monkeypatch.setattr(authorship, "get_graphiti_client", lambda: client)
    return asyncio.run(authorship.attach_author("e1", "owner"))


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


@pytest.mark.parametrize(
    "exc", [KeyboardInterrupt, SystemExit, _Custom, RuntimeError])
def test_hostile_class_fails_closed_clean(monkeypatch, exc):
    with pytest.raises(RuntimeError, match="malformed attestation") as caught:
        _attach(monkeypatch, _hostile(exc))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("spoof", [dict, str, list])
def test_spoofed_class_fails_closed(monkeypatch, spoof):
    class Spoof:
        @property
        def __class__(self):
            return spoof
    with pytest.raises(RuntimeError, match="malformed attestation"):
        _attach(monkeypatch, Spoof())


class _ForgedDict(dict):
    def get(self, key, default=None):
        return "e1"  # forged uuid over empty storage


def test_dict_subclass_read_through_base(monkeypatch):
    with pytest.raises(RuntimeError, match="malformed attestation"):
        _attach(monkeypatch, _ForgedDict(uuid="other"))


@pytest.mark.parametrize("record", [{"uuid": "e1"}, _ForgedDict(uuid="e1")])
def test_honest_record_still_attaches(monkeypatch, record):
    assert _attach(monkeypatch, record) is None


@pytest.mark.parametrize("record", [42, None, {"uuid": "other"}, {}])
def test_malformed_record_still_refused(monkeypatch, record):
    with pytest.raises(RuntimeError, match="malformed attestation"):
        _attach(monkeypatch, record)
