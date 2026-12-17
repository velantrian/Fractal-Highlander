"""Bootstrap non-graph categories, wave: network clients/servers/transports.

Protocol clients (FTP/SMTP beside the already-refused socket and
HTTPConnection, IMAP/POP3), urllib opener/handlers, an XML-RPC
transport (beside the already-refused ServerProxy), socketserver
servers/request handlers (HTTP/XML-RPC servers ride on BaseServer),
asyncio transports/protocols, shared memory, a ctypes byref argument,
a WeakSet, a decimal localcontext manager, a warnings catch_warnings
manager and inspect BoundArguments attested as the ready graph
(2026-12-16 probe of 70 stdlib objects: these were holes;
ConfigParser/email.Message/sqlite3/Mock/MagicMock/shelve/dbm/mmap
were already refused, SimpleNamespace control stays legal).
IMAP/POP3/SharedMemory are built via __new__ only: the category gate
is type-only and no connection or shared segment must be opened.
"""
import asyncio
import ctypes
import decimal
import ftplib
import imaplib
import inspect
import multiprocessing.shared_memory
import poplib
import smtplib
import socketserver
import types
import urllib.request
import warnings
import weakref
import xmlrpc.client

import pytest

from core import bootstrap
from core.bootstrap import _is_not_a_graph

NON_GRAPHS = [
    ftplib.FTP(),
    smtplib.SMTP(),
    object.__new__(imaplib.IMAP4),
    object.__new__(poplib.POP3),
    urllib.request.OpenerDirector(),
    urllib.request.HTTPCookieProcessor(),
    xmlrpc.client.Transport(),
    object.__new__(socketserver.BaseServer),
    object.__new__(socketserver.BaseRequestHandler),
    asyncio.Transport(),
    asyncio.DatagramTransport(),
    asyncio.Protocol(),
    asyncio.DatagramProtocol(),
    object.__new__(multiprocessing.shared_memory.SharedMemory),
    ctypes.byref(ctypes.c_int(1)),
    weakref.WeakSet(),
    decimal.localcontext(),
    warnings.catch_warnings(),
    inspect.signature(lambda x: x).bind(1),
]


@pytest.mark.parametrize("obj", NON_GRAPHS,
                         ids=lambda o: type(o).__name__)
def test_network_transport_objects_are_not_a_graph(obj):
    assert _is_not_a_graph(obj) is True


def test_simple_namespace_control_stays_legal():
    assert _is_not_a_graph(types.SimpleNamespace()) is False


@pytest.mark.parametrize("obj", NON_GRAPHS,
                         ids=lambda o: type(o).__name__)
@pytest.mark.asyncio
async def test_ensure_ready_refuses_non_graph(monkeypatch, obj):
    class _C:
        def ensure_ready(self):
            async def _c():
                return obj
            return _c()

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _C())
    with pytest.raises(RuntimeError, match="did not become ready"):
        await bootstrap.ensure_graphiti_ready()


@pytest.mark.asyncio
async def test_ensure_ready_accepts_honest_graph(monkeypatch):
    graph = types.SimpleNamespace(name="real-graph")

    class _C:
        def ensure_ready(self):
            async def _c():
                return graph
            return _c()

    monkeypatch.setattr(bootstrap, "get_graphiti_client", lambda: _C())
    assert await bootstrap.ensure_graphiti_ready() is graph
