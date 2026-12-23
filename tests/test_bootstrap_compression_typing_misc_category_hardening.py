"""Bootstrap non-graph categories, wave: compression/typing/misc.

Compression codecs, browser launchers, typing/dataclass constructs,
context managers, profile/pstats/rlcompleter/filecmp, optparse
values/options/formatters, tracemalloc frames/statistics/filters,
symtable Symbol, modulefinder Module, zipimporter, importlib
metadata, configparser interpolation, csv sniffer/dialects, cookie
and cookie policy, XML-RPC dispatcher, WSGI handlers, email feed
parsers/content managers, wave reader/writer, asyncio TaskGroup/
event loop/timeout, multiprocessing managers/contexts, logging
configurators/queue listener, difflib HtmlDiff, ElementTree parsers
and zipfile.Path attested as the ready graph (2026-12-16 probe, run
twice identical: 56 real holes of 73 objects, plus 8 extra spellings
probed the same evening; typing Any/Optional/Annotated/Literal,
ContextDecorator, shlex, tracemalloc Traceback, SectionProxy, HTTP/
XML-RPC/WSGI servers, HeaderRegistry, NonCallableMock, _patch,
TextCalendar, StreamRecoder, symtable Function and os.DirEntry were
already refused, SimpleNamespace control stays legal). Base classes
cover the spellings: BackgroundBrowser via BaseBrowser, closing/
suppress/redirect_*/nullcontext via AbstractContextManager,
aclosing via AbstractAsyncContextManager, IndentedHelpFormatter via
HelpFormatter, Filter/DomainFilter via tracemalloc.BaseFilter,
Basic/ExtendedInterpolation via Interpolation, excel/excel_tab via
csv.Dialect, DefaultCookiePolicy via CookiePolicy, SimpleHandler
via wsgiref BaseHandler, BytesFeedParser via FeedParser, selector
loops via AbstractEventLoop, SyncManager via BaseManager, fork/
spawn via BaseContext, DictConfigurator via BaseConfigurator.
"""
import asyncio
import bz2
import configparser
import contextlib
import csv
import dataclasses
import difflib
import email.contentmanager
import email.feedparser
import filecmp
import http.cookiejar
import importlib.metadata
import io
import logging.config
import logging.handlers
import lzma
import modulefinder
import multiprocessing.context
import multiprocessing.managers
import optparse
import profile
import pstats
import queue
import rlcompleter
import symtable
import sys
import tracemalloc
import types
import typing
import wave
import webbrowser
import wsgiref.handlers
import xml.etree.ElementTree
import xmlrpc.server
import zipfile
import zipimport
import zlib

import pytest

from core import bootstrap
from core.bootstrap import _is_not_a_graph

def _wave(cls):
    obj = object.__new__(cls)
    obj._i_opened_the_file = None
    obj._file = None
    return obj


NON_GRAPHS = [
    zlib.compressobj(),
    zlib.decompressobj(),
    bz2.BZ2Compressor(),
    bz2.BZ2Decompressor(),
    lzma.LZMACompressor(),
    lzma.LZMADecompressor(),
    object.__new__(webbrowser.BaseBrowser),
    object.__new__(webbrowser.BackgroundBrowser),
    typing.TypeVar("T"),
    typing.ParamSpec("P"),
    typing.ForwardRef("int"),
    dataclasses.field(),
    dataclasses.InitVar[int],
    contextlib.closing(io.StringIO()),
    contextlib.suppress(ValueError),
    contextlib.redirect_stdout(io.StringIO()),
    contextlib.redirect_stderr(io.StringIO()),
    contextlib.nullcontext(),
    contextlib.aclosing(io.StringIO()),
    profile.Profile(),
    object.__new__(pstats.Stats),
    rlcompleter.Completer(),
    object.__new__(filecmp.dircmp),
    optparse.Values(),
    optparse.Option("--x"),
    optparse.OptionGroup(optparse.OptionParser(), "g"),
    optparse.HelpFormatter(2, 24, 80, 1),
    optparse.IndentedHelpFormatter(),
    object.__new__(tracemalloc.Frame),
    object.__new__(tracemalloc.Statistic),
    object.__new__(tracemalloc.StatisticDiff),
    tracemalloc.Filter(True, "f.py"),
    object.__new__(tracemalloc.DomainFilter),
    list(symtable.symtable("x=1", "<t>", "exec").get_symbols())[0],
    modulefinder.Module("m", "/tmp/m.py"),
    object.__new__(zipimport.zipimporter),
    importlib.metadata.EntryPoint("n", "m:f", "g"),
    object.__new__(importlib.metadata.Distribution),
    configparser.BasicInterpolation(),
    configparser.ExtendedInterpolation(),
    csv.Sniffer(),
    csv.excel(),
    csv.excel_tab(),
    object.__new__(http.cookiejar.Cookie),
    http.cookiejar.CookiePolicy(),
    http.cookiejar.DefaultCookiePolicy(),
    xmlrpc.server.SimpleXMLRPCDispatcher(),
    object.__new__(wsgiref.handlers.BaseHandler),
    object.__new__(wsgiref.handlers.SimpleHandler),
    email.feedparser.FeedParser(),
    email.feedparser.BytesFeedParser(),
    email.contentmanager.ContentManager(),
    email.contentmanager.raw_data_manager,
    _wave(wave.Wave_read),
    _wave(wave.Wave_write),
    object.__new__(asyncio.AbstractEventLoop),
    object.__new__(multiprocessing.managers.BaseManager),
    object.__new__(multiprocessing.managers.SyncManager),
    multiprocessing.context.ForkContext(),
    multiprocessing.context.SpawnContext(),
    logging.config.BaseConfigurator({}),
    logging.config.DictConfigurator({}),
    logging.handlers.QueueListener(queue.Queue()),
    difflib.HtmlDiff(),
    xml.etree.ElementTree.XMLParser(),
    xml.etree.ElementTree.TreeBuilder(),
    xml.etree.ElementTree.XMLPullParser(),
    object.__new__(zipfile.Path),
]
if sys.version_info >= (3, 11):  # the types do not exist before it
    NON_GRAPHS += [
        typing.TypeVarTuple("Ts"),
        asyncio.TaskGroup(),
        object.__new__(asyncio.Timeout),
    ]


@pytest.mark.parametrize("obj", NON_GRAPHS,
                         ids=lambda o: type(o).__name__)
def test_compression_typing_misc_objects_are_not_a_graph(obj):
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
