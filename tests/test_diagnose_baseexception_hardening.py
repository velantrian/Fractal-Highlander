"""scripts/diagnose.py check_* fail-closed hardening (2026-12-17 probe).

The three checks promise False on failure but caught only Exception:
a hostile provider/driver object raising KeyboardInterrupt /
SystemExit / custom BaseException (secret in message) escaped
verbatim, and a list-subclass embedding with forged __len__ attested
dimension 1536 over an empty list. Genuine outer cancellation must
still propagate (bounded_await contract).
"""
import asyncio
import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

SECRET = "SECRET-DIAGNOSE-TEST"


class Forged(BaseException):
    pass


def _diagnose(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-visible")
    spec = importlib.util.spec_from_file_location(
        "diagnose_mod_hardening", SCRIPTS / "diagnose.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bounded_returning(value):
    async def fake(awaitable, timeout):
        return value
    return fake


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit,
                                      Forged, RuntimeError])
def test_openai_hostile_data_fails_closed(monkeypatch, capsys, exc_type):
    mod = _diagnose(monkeypatch)

    class Hostile:
        @property
        def data(self):
            raise exc_type(SECRET)

    monkeypatch.setattr(mod, "bounded_await", _bounded_returning(Hostile()))
    assert asyncio.run(mod.check_openai()) is False
    assert SECRET not in capsys.readouterr().out


def test_openai_hostile_embedding_class_fails_closed(monkeypatch, capsys):
    mod = _diagnose(monkeypatch)

    class HostileClass:
        @property
        def __class__(self):
            raise KeyboardInterrupt(SECRET)

    class Item:
        embedding = HostileClass()

    class Resp:
        data = [Item()]

    monkeypatch.setattr(mod, "bounded_await", _bounded_returning(Resp()))
    assert asyncio.run(mod.check_openai()) is False
    assert SECRET not in capsys.readouterr().out


def test_openai_forged_embedding_len_not_attested(monkeypatch, capsys):
    mod = _diagnose(monkeypatch)

    class ForgedList(list):
        def __len__(self):
            return 1536

    class Item:
        embedding = ForgedList()

    class Resp:
        data = [Item()]

    monkeypatch.setattr(mod, "bounded_await", _bounded_returning(Resp()))
    assert asyncio.run(mod.check_openai()) is False
    assert "1536" not in capsys.readouterr().out


def test_openai_honest_embedding_still_true(monkeypatch):
    mod = _diagnose(monkeypatch)

    class Item:
        embedding = [0.1, 0.2, 0.3]

    class Resp:
        data = [Item()]

    monkeypatch.setattr(mod, "bounded_await", _bounded_returning(Resp()))
    assert asyncio.run(mod.check_openai()) is True


def test_openai_genuine_cancellation_propagates(monkeypatch):
    mod = _diagnose(monkeypatch)

    async def cancelled(awaitable, timeout):
        raise asyncio.CancelledError()

    monkeypatch.setattr(mod, "bounded_await", cancelled)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(mod.check_openai())


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, Forged])
def test_graphiti_sync_ensure_ready_fails_closed(monkeypatch, capsys,
                                                 exc_type):
    mod = _diagnose(monkeypatch)
    import core.graphiti_client as gc

    class Client:
        def ensure_ready(self):
            raise exc_type(SECRET)

    monkeypatch.setattr(gc, "get_graphiti_client", lambda: Client())
    assert asyncio.run(mod.check_graphiti()) is False
    assert SECRET not in capsys.readouterr().out
