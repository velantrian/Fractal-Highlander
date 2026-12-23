"""
Bootstrap utilities for initializing Graphiti and application state.
"""

import argparse
import bz2
import bdb
import array
import ast
import asyncio
import asyncio.protocols
import asyncio.transports
import calendar
import code
import cmd
import cProfile
import codecs
import collections
import collections.abc
import concurrent.futures
import configparser
import contextlib
import contextvars
import dataclasses
import csv
import ctypes
import datetime
import decimal
import difflib
import dis
import doctest
import email.charset
import email.contentmanager
import email.feedparser
import email.generator
import email.header
import email.headerregistry
import email.parser
import email.policy
import enum
import filecmp
import ftplib
import functools
import gettext
import graphlib
import hashlib
import hmac
import html.parser
import http.client
import http.cookiejar
import imaplib
import importlib.metadata
import importlib.machinery
import inspect
import io
import math
import lzma
import mimetypes
import modulefinder
import modulefinder
import ipaddress
import json
import logging
import logging.config
import logging.handlers
import multiprocessing
import multiprocessing.connection
import multiprocessing.context
import multiprocessing.managers
import multiprocessing.pool
import multiprocessing.queues
import multiprocessing.shared_memory
import multiprocessing.sharedctypes
import multiprocessing.synchronize
import netrc
import numbers
import operator
import optparse
import os
import pickle
import plistlib
import poplib
import pprint
import profile
import pstats
import pydoc
import queue
import random
import rlcompleter
import re
import reprlib
import sched
import smtplib
import selectors
import socket
import socketserver
import ssl
import statistics
import string
import symtable
import struct
import subprocess
import tarfile
import tempfile
import textwrap
import tokenize
import trace
import tracemalloc
import timeit
import threading
import typing
import types
import unittest
import unittest.mock
import urllib.request
import urllib.robotparser
import wave
import webbrowser
import wsgiref.handlers
import venv
import warnings
import uuid
import weakref
import xdrlib
import xml.dom
import xml.etree.ElementTree
import xml.parsers.expat
import xml.sax.handler
import xml.sax.xmlreader
import xmlrpc.client
import xmlrpc.server
import zipfile
import zipimport
import zlib
import zoneinfo

from core.cancellation import cancel_requests, note_outer_cancellation
from core.graphiti_client import get_graphiti_client

# Categories added to the standard library after Python 3.10: where the
# type does not exist, no instance of it can be offered as the graph.
_NEWER_STDLIB_TYPES = tuple(
    getattr(module, name)
    for module, names in (
        # 3.11
        (asyncio, ("Barrier", "Runner", "TaskGroup", "Timeout")),
        (importlib.machinery, ("NamespaceLoader",)),
        (enum, ("member", "nonmember")),
        # TypeVarTuple 3.11, TypeAliasType 3.12
        (typing, ("TypeVarTuple", "TypeAliasType")),
    )
    for name in names if hasattr(module, name))

# The client's own ensure_ready bound is 300s by default; this gate adds a
# small margin and, unlike a bare await, also bounds a wrapper/foreign
# client whose ensure_ready never returns. The inner initialization is
# shielded by the client, so timing out here does not cancel it.
_READY_TIMEOUT_SECONDS = 330.0

# A ready value is the initialized graph object. Scalars and plain
# containers are never that object, however truthy: True/"ready"/["x"]
# attested as "ready" would hand callers a non-graph to run memory
# operations against. Truthiness itself is never consulted -- a hostile
# __bool__ can lie, raise (leaking driver text), or hang, and an honest
# graph object's __bool__ says nothing about readiness.
# The same holds for the other value categories that can never be a
# graph instance of any (interchangeable) store: a nested awaitable
# (the caller would run memory operations against an un-awaited
# coroutine/Future), an exception, a class/module/function, a number
# (Decimal/Fraction included), a date/time, a UUID, a path, or a
# memoryview/range/slice. The same holds for an iterator/generator
# (a one-shot cursor, not a store), any Mapping/Sequence container
# (deque/array/ChainMap/mappingproxy included), a regex Pattern or
# Match, an IO stream, an Enum member, a weakref, a lock, a code/
# cell/frame object, or a descriptor object. The same categories in
# other spellings are not a graph either: the other sync primitives
# (Event/Condition/Semaphore/Barrier, threading or asyncio), a
# Thread, a Queue, callable helpers (partial, operator getters/
# methodcaller, an lru_cache wrapper, cached_property), a raw socket
# (a stream, like the IO objects), or a scalar value object (Random,
# a hash, an IP address/network/interface). Pending work and execution
# machinery are not a graph either: a concurrent.futures Future (not
# awaitable, so the nested-awaitable gate misses it) or Executor, an
# asyncio Handle/Queue/StreamReader/StreamWriter, a multiprocessing
# Process or subprocess.Popen. Nor are context/thread-local state
# holders (contextvars Context/ContextVar, threading.local) or the
# Ellipsis/NotImplemented singleton placeholders. The multiprocessing
# spellings of the sync/queue/shared-state categories, a Pool, and
# type/descriptor proxies (UnionType, DynamicClassAttribute, super,
# weakref.finalize) are the same non-graph categories again. A merely
# Iterable
# wrapper is NOT rejected: a store may legitimately iterate nodes.
# This stays tool-agnostic: no attribute of any particular graph
# engine is required, only that the value is an ordinary object
# rather than one of these non-graph categories.
_NOT_A_GRAPH = (numbers.Number, bool, int, float, complex,
                str, bytes, bytearray, memoryview,
                list, tuple, set, frozenset, dict, range, slice,
                BaseException, type, types.ModuleType,
                types.FunctionType, types.BuiltinFunctionType,
                types.MethodType, datetime.date, datetime.time,
                datetime.timedelta, uuid.UUID, os.PathLike,
                collections.abc.Iterator, collections.abc.Mapping,
                collections.abc.Sequence, types.AsyncGeneratorType,
                re.Pattern, re.Match, io.IOBase, enum.Enum,
                weakref.ReferenceType, type(threading.Lock()),
                type(threading.RLock()), types.CodeType,
                types.CellType, types.FrameType, types.TracebackType,
                classmethod, staticmethod, property,
                types.GetSetDescriptorType, types.MemberDescriptorType,
                types.WrapperDescriptorType, types.MethodDescriptorType,
                types.ClassMethodDescriptorType,
                # Sync primitives/thread/queue: locks above, the rest
                # of the same category here. threading Event/
                # Condition/Semaphore are factories, so their product
                # types are taken from one cheap instance each.
                threading.Thread, threading.Barrier,
                type(threading.Event()), type(threading.Condition()),
                type(threading.Semaphore()),
                type(threading.BoundedSemaphore()),
                asyncio.Lock, asyncio.Event, asyncio.Semaphore,
                asyncio.Condition,
                queue.Queue, queue.SimpleQueue,
                # Callable helpers: functions above, these spellings
                # of "a callable, not a store" here.
                functools.partial, functools.cached_property,
                type(functools.lru_cache()(lambda: None)),
                operator.itemgetter, operator.attrgetter,
                operator.methodcaller,
                socket.socket, random.Random,
                type(hashlib.sha256()), type(hashlib.blake2b()),
                ipaddress.IPv4Address, ipaddress.IPv6Address,
                ipaddress.IPv4Network, ipaddress.IPv6Network,
                ipaddress.IPv4Interface, ipaddress.IPv6Interface,
                # Pending work / execution machinery: a nested Future
                # in its non-awaitable spelling, executors, scheduled
                # handles, asyncio queues/streams, child processes.
                concurrent.futures.Future, concurrent.futures.Executor,
                asyncio.Handle, asyncio.Queue,
                asyncio.StreamReader, asyncio.StreamWriter,
                multiprocessing.Process, subprocess.Popen,
                # Context/thread-local state holders and the singleton
                # placeholders.
                contextvars.Context, contextvars.ContextVar,
                type(threading.local()),
                type(Ellipsis), type(NotImplemented),
                # Virtual-ABC spellings whose real MRO carries none of
                # the categories above (deque/array/mappingproxy via
                # Sequence/Mapping hooks, Decimal via Number, a path
                # via PathLike), and weakref proxies: a proxy is not
                # the graph itself, and a dead one must fail closed
                # here, not raise ReferenceError out of the gate.
                collections.deque, array.array, types.MappingProxyType,
                decimal.Decimal, os.PathLike,
                weakref.ProxyType, weakref.CallableProxyType,
                # The multiprocessing spellings of the sync/queue/
                # pending-work categories above (threading/asyncio/
                # queue forms and mp Process were already refused):
                # SemLock covers Lock/RLock/Semaphore/BoundedSemaphore,
                # SynchronizedBase covers Value/Array shared state.
                # Plus type/descriptor proxies: a UnionType, a
                # DynamicClassAttribute, a super proxy and a
                # weakref.finalize cleanup registration.
                multiprocessing.synchronize.SemLock,
                multiprocessing.synchronize.Event,
                multiprocessing.synchronize.Condition,
                multiprocessing.synchronize.Barrier,
                multiprocessing.queues.Queue,
                multiprocessing.queues.SimpleQueue,
                multiprocessing.sharedctypes.SynchronizedBase,
                multiprocessing.connection.Connection,
                multiprocessing.connection.Listener,
                multiprocessing.pool.Pool,
                multiprocessing.pool.ThreadPool,
                multiprocessing.pool.ApplyResult,
                types.UnionType, types.DynamicClassAttribute,
                super, weakref.finalize,
                # Set/async-iteration/callable ABC spellings and the
                # remaining stdlib value/machinery categories: a
                # tzinfo/ZoneInfo, HMAC, SSL context/BIO, selector,
                # ctypes library/C datum, logger, asyncio Runner,
                # struct/JSON/pickle codecs, exit stack, topological
                # sorter, Template, Signature, AST node, ZipInfo,
                # HTTP/XML-RPC connection proxies and an argparse
                # Namespace are none of them a graph store either.
                # (types.SimpleNamespace stays legal: it is the
                # honest duck-typed graph stand-in callers use.)
                collections.abc.Set, collections.abc.MutableSet,
                collections.abc.AsyncIterator,
                collections.abc.AsyncIterable,
                collections.abc.Callable,
                datetime.tzinfo, zoneinfo.ZoneInfo, hmac.HMAC,
                ssl.SSLContext, ssl.MemoryBIO, selectors.BaseSelector,
                ctypes.CDLL, ctypes._SimpleCData, ctypes.Structure,
                ctypes.Union, ctypes.Array,
                logging.Logger, logging.LoggerAdapter, logging.Handler,
                struct.Struct,
                json.JSONEncoder, json.JSONDecoder,
                pickle.Pickler, pickle.Unpickler,
                contextlib.ExitStack, contextlib.AsyncExitStack,
                graphlib.TopologicalSorter, string.Template,
                inspect.Signature, inspect.Parameter, ast.AST,
                zipfile.ZipInfo, http.client.HTTPConnection,
                xmlrpc.client.ServerProxy, argparse.Namespace,
                # A finished child-process result, an HTTP request
                # descriptor, a calendar calculator and a sequence
                # matcher attested as the ready graph (2026-12-16
                # probe: 4 holes, SimpleNamespace control legal).
                subprocess.CompletedProcess, urllib.request.Request,
                calendar.Calendar, difflib.SequenceMatcher,
                # Archive/codec/parser handles and value objects
                # attested as the ready graph (2026-12-16 probe: 13
                # holes; ZipInfo/Element/csv reader/gzip spellings
                # were already refused, SimpleNamespace stays legal).
                zipfile.ZipFile, tarfile.TarFile,
                type(csv.writer(io.StringIO())), csv.DictWriter,
                sched.scheduler, tempfile.TemporaryDirectory,
                codecs.IncrementalEncoder, codecs.IncrementalDecoder,
                http.cookiejar.CookieJar,
                xml.etree.ElementTree.ElementTree,
                html.parser.HTMLParser, decimal.Context,
                statistics.NormalDist,
                # Network clients/servers/transports and adjacent
                # machinery attested as the ready graph (2026-12-16
                # probe of 70 stdlib objects: 19 holes here;
                # ConfigParser/email.Message/sqlite3/Mock/shelve/
                # dbm/mmap were already refused, SimpleNamespace
                # stays legal). Base classes cover the spellings:
                # FTP_TLS/SMTP_SSL/IMAP4_SSL/POP3_SSL, every urllib
                # handler, HTTP/XML-RPC servers via BaseServer and
                # their handlers, all asyncio transports/protocols.
                # Deprecated telnetlib/nntplib are not imported here:
                # importing them would warn on every bootstrap.
                ftplib.FTP, smtplib.SMTP, imaplib.IMAP4, poplib.POP3,
                urllib.request.OpenerDirector,
                urllib.request.BaseHandler, xmlrpc.client.Transport,
                socketserver.BaseServer,
                socketserver.BaseRequestHandler,
                asyncio.transports.BaseTransport,
                asyncio.protocols.BaseProtocol,
                multiprocessing.shared_memory.SharedMemory,
                type(ctypes.byref(ctypes.c_int())), weakref.WeakSet,
                type(decimal.localcontext()), warnings.catch_warnings,
                inspect.BoundArguments,
                # CLI/logging/test/debug machinery attested as the
                # ready graph (2026-12-16 probe twice: 28 holes;
                # argparse Action/LoggerAdapter/TestSuite/TestCase
                # already refused, SimpleNamespace stays legal).
                # pdb.Pdb rides on bdb.Bdb + cmd.Cmd, gettext
                # GNUTranslations on NullTranslations, email.policy
                # default is an EmailPolicy instance.
                argparse.ArgumentParser, optparse.OptionParser,
                email.parser.Parser, email.parser.BytesParser,
                email.policy.EmailPolicy,
                logging.LogRecord, logging.Formatter, logging.Filter,
                unittest.TestResult, unittest.TestLoader,
                unittest.TextTestRunner,
                doctest.DocTestFinder, doctest.DocTestParser,
                bdb.Bdb, bdb.Breakpoint, cProfile.Profile,
                timeit.Timer, dis.Bytecode, pprint.PrettyPrinter,
                reprlib.Repr, textwrap.TextWrapper, string.Formatter,
                difflib.Differ, gettext.NullTranslations, cmd.Cmd,
                venv.EnvBuilder,
                # XML/import/misc machinery attested as the ready
                # graph (2026-12-16 probe twice: 33 holes of 46;
                # codeop.Compile/ModuleInfo/mailbox/cookies already
                # refused, SimpleNamespace stays legal). Base
                # classes cover the spellings: XMLGenerator via
                # ContentHandler, XMLFilterBase/ExpatParser via
                # XMLReader, NodeTransformer via NodeVisitor,
                # BytesGenerator via Generator, TextDoc/HTMLDoc via
                # pydoc.Doc, InteractiveConsole via
                # InteractiveInterpreter, minidom.Document via
                # xml.dom.Node, Logger via logging.Filterer.
                # Import loaders/finders have no shared concrete
                # base in the real MRO (the importlib.abc spellings
                # are virtual), so they are listed concretely.
                xml.sax.handler.ContentHandler,
                xml.sax.handler.ErrorHandler,
                xml.sax.handler.EntityResolver,
                xml.sax.handler.DTDHandler,
                xml.sax.xmlreader.XMLReader,
                xml.parsers.expat.XMLParserType, xml.dom.Node,
                xdrlib.Packer, xdrlib.Unpacker,
                modulefinder.ModuleFinder,
                code.InteractiveInterpreter,
                importlib.machinery.SourceFileLoader,
                importlib.machinery.SourcelessFileLoader,
                importlib.machinery.ExtensionFileLoader,
                importlib.machinery.FileFinder,
                importlib.machinery.BuiltinImporter,
                importlib.machinery.FrozenImporter,
                importlib.machinery.PathFinder,
                importlib.machinery.WindowsRegistryFinder,
                importlib.machinery.ModuleSpec,
                mimetypes.MimeTypes, netrc.netrc,
                email.generator.Generator, email.header.Header,
                email.charset.Charset, tokenize.Untokenizer,
                ast.NodeVisitor, symtable.SymbolTable, trace.Trace,
                tracemalloc.Snapshot, inspect.BlockFinder,
                pydoc.Doc, logging.Filterer, logging.Manager,
                warnings.WarningMessage,
                # Compression/typing/misc machinery attested as
                # the ready graph (2026-12-16 probe twice: 56
                # holes of 73, plus 8 extra spellings; typing
                # Any/Optional/Annotated/Literal, servers,
                # HeaderRegistry, NonCallableMock, TextCalendar,
                # StreamRecoder, symtable Function and DirEntry
                # already refused, SimpleNamespace stays legal).
                # Base classes cover the spellings:
                # BackgroundBrowser, closing/suppress/redirect_*/
                # nullcontext via AbstractContextManager,
                # aclosing via AbstractAsyncContextManager,
                # IndentedHelpFormatter, tracemalloc filters via
                # BaseFilter, interpolations, csv dialects,
                # DefaultCookiePolicy, SimpleHandler,
                # BytesFeedParser, selector loops, SyncManager,
                # fork/spawn contexts, DictConfigurator.
                type(zlib.compressobj()),
                type(zlib.decompressobj()),
                bz2.BZ2Compressor, bz2.BZ2Decompressor,
                lzma.LZMACompressor, lzma.LZMADecompressor,
                webbrowser.BaseBrowser,
                typing.TypeVar, typing.ParamSpec,
                typing.ForwardRef,
                dataclasses.Field, dataclasses.InitVar,
                contextlib.AbstractContextManager,
                contextlib.AbstractAsyncContextManager,
                profile.Profile, pstats.Stats,
                rlcompleter.Completer, filecmp.dircmp,
                optparse.Values, optparse.Option,
                optparse.OptionGroup, optparse.HelpFormatter,
                tracemalloc.Frame, tracemalloc.Statistic,
                tracemalloc.StatisticDiff, tracemalloc.BaseFilter,
                symtable.Symbol, modulefinder.Module,
                zipimport.zipimporter,
                importlib.metadata.EntryPoint,
                importlib.metadata.Distribution,
                configparser.Interpolation, csv.Sniffer,
                csv.Dialect, http.cookiejar.Cookie,
                http.cookiejar.CookiePolicy,
                xmlrpc.server.SimpleXMLRPCDispatcher,
                wsgiref.handlers.BaseHandler,
                email.feedparser.FeedParser,
                email.contentmanager.ContentManager,
                wave.Wave_read, wave.Wave_write,
                asyncio.AbstractEventLoop,
                *_NEWER_STDLIB_TYPES,
                multiprocessing.managers.BaseManager,
                multiprocessing.context.BaseContext,
                logging.config.BaseConfigurator,
                logging.handlers.QueueListener,
                difflib.HtmlDiff,
                xml.etree.ElementTree.XMLParser,
                xml.etree.ElementTree.TreeBuilder,
                xml.etree.ElementTree.XMLPullParser,
                zipfile.Path,
                # Value/machinery leftovers attested as the ready
                # graph (2026-12-17 probe twice: 26 holes of 56,
                # plus 6 extra spellings; Headers/pointer/mock
                # callables/os entries/email messages/containers/
                # cookies/config/mailbox/typing aliases already
                # refused, SimpleNamespace and a plain dataclass
                # instance stay legal). Base classes cover the
                # spellings: argparse formatter subclasses via
                # HelpFormatter, mutually-exclusive group via
                # _ArgumentGroup, logging styles via PercentStyle,
                # DebugRunner via DocTestRunner, pydll via
                # LibraryLoader. Private sentinel/dataclass-params
                # classes are taken from one cheap instance each.
                plistlib.UID, urllib.robotparser.RobotFileParser,
                tarfile.TarInfo, xml.etree.ElementTree.QName,
                email.headerregistry.Address,
                email.headerregistry.Group, contextvars.Token,
                ctypes.LibraryLoader, enum.auto,
                type(dataclasses.dataclass(
                    type("_P", (), {"__annotations__": {}}))
                    .__dataclass_params__),
                argparse.HelpFormatter, argparse._ArgumentGroup,
                logging.PercentStyle, logging.PlaceHolder,
                type(unittest.mock.sentinel),
                type(unittest.mock.sentinel.foo),
                doctest.Example, doctest.DocTest,
                doctest.OutputChecker, doctest.DocTestRunner,
                ssl.SSLObject)


# True MRO / class dict via type's own descriptors: a hostile
# metaclass can forge type(obj).__mro__ (EvilList(list) attested as a
# ready graph), raise driver text from vars(cls)/__dict__, and raise
# or lie from __hash__/__eq__ -- so category checks use these
# descriptors and identity comparisons only, never set/tuple
# membership over classes (2026-12-16 probe).
_TYPE_MRO = vars(type)["__mro__"]
_TYPE_DICT = vars(type)["__dict__"]


def _real_mro(obj):
    return _TYPE_MRO.__get__(type(obj))


def _real_class_dict(cls):
    return _TYPE_DICT.__get__(cls)


def _has_dunder(obj, name):
    return any(name in _real_class_dict(cls) for cls in _real_mro(obj))


def _mro_has(obj, category):
    return any(cls is category for cls in _real_mro(obj))


def _is_awaitable_real(obj):
    # inspect.isawaitable consults obj.__class__; a hostile __class__
    # property can raise (leaking driver text), lie, or hang -- the
    # same reason __bool__ is never consulted. The real type's MRO
    # says whether __await__ exists.
    return _has_dunder(obj, "__await__")


def _is_not_a_graph(ready):
    # Category from the real type only, never isinstance(): isinstance
    # consults __class__, so a raising __class__ property leaked raw
    # text past the type-only contract and a dead weakref.proxy raised
    # ReferenceError instead of failing closed. The dunder checks keep
    # the ABC-hook categories (Iterator/Mapping/Sequence/PathLike
    # spellings a user class can take without inheriting them).
    if any(cls is category
           for cls in _real_mro(ready) for category in _NOT_A_GRAPH):
        return True
    # A class defining __class__ itself is hostile/exotic: every
    # downstream isinstance() would consult it and could raise, lie
    # or hang, so it is never attested as the ready graph.
    if any("__class__" in _real_class_dict(cls) for cls in _real_mro(ready)
           if cls is not object):
        return True
    # Duck-typed spellings of the categories above: callable,
    # descriptor, buffer exporter and async iterator/iterable objects
    # are helpers/cursors, not a store, even without the ABCs.
    if any(_has_dunder(ready, name) for name in (
            "__next__", "__fspath__", "__call__", "__get__",
            "__buffer__", "__aiter__", "__anext__")):
        return True
    return _has_dunder(ready, "__getitem__") and (
        _has_dunder(ready, "__len__") or _has_dunder(ready, "__iter__"))



class _GateTimeout(Exception):
    """This gate's own deadline expired (not a client-raised error)."""


class _ClientBaseException(Exception):
    """Client/cleanup raised a BaseException (converted, type-only).

    KeyboardInterrupt/SystemExit inside the awaited client coroutine
    are re-raised by asyncio out of the task step: the caller saw a
    forged cancellation and the secret-carrying exception then killed
    the process at loop shutdown (2026-12-17 probe, 9 holes), the
    same mirror driver_bounds closed. Conversion happens inside our
    own exact Task (see _await_until), so the hostile BaseException
    never becomes a task result. Genuine outer cancellation arrives
    as CancelledError at an await point and is unaffected; a genuine
    Ctrl+C delivered while client code runs synchronously is
    converted too -- an untrusted client must not own process death.
    """


def _fresh_cancellation(entry_cancelling):
    """True only for a cancellation requested during this gate call.

    cancelling() counts every request ever made: a caller that
    survived an earlier cancellation still reads >0, so a bare >0
    check lets a self-cancelling client forge outer cancellation
    (and rejects an honest graph) for such a caller.
    """
    current = asyncio.current_task()
    return current is not None and cancel_requests(current) > entry_cancelling


# Abandoned work the gate stopped waiting for: a client/cleanup task
# suppressing CancelledError, or a sync close() hanging in its daemon
# thread. Tracked (list, identity-pruned: a foreign Task subclass may
# forge __hash__) so references survive and exceptions are consumed;
# neither can be killed from here, so a suppressing task may still
# land late work and a hung close thread leaks until process exit --
# that residual is honest, the gate itself never waits past deadline.
_ABANDONED_TASKS: list = []
_ABANDONED_THREADS: list = []


def _abandon(task):
    _ABANDONED_TASKS.append(task)

    def _consume(done):
        for i, item in enumerate(_ABANDONED_TASKS):
            if item is done:
                del _ABANDONED_TASKS[i]
                break
        try:
            if not asyncio.Future.cancelled(done):
                asyncio.Future.exception(done)
        except BaseException:
            pass

    try:
        asyncio.Future.add_done_callback(task, _consume)
    except BaseException:
        pass


async def _await_until(coro, deadline, loop):
    """Await an exact coroutine until ``deadline``; no grace period.

    wait_for does not hold the bound against a coroutine suppressing
    CancelledError (it hangs, or attests the late/forged return, and
    swallows outer cancellation the same way). Here the coroutine runs
    in our own Task under asyncio.wait(timeout=remaining); on expiry
    or outer cancellation the task is cancelled, abandoned/tracked,
    and the gate itself raises at once. Inner exceptions propagate
    unchanged for the caller to classify type-only.
    """
    # Exact Task, never ensure_future: that honours the loop's task
    # factory, and a foreign client can install one during its
    # synchronous ensure_ready() phase returning a Task subclass with
    # forged result() (attests a graph the coroutine never produced,
    # or hangs the gate synchronously past the deadline), forged
    # cancel() (timed-out work survives), or a deaf
    # add_done_callback() (an honest ready never wakes the wait).
    # Constructing asyncio.Task directly bypasses the factory; the
    # unbound cancel/result and identity done-check keep even that
    # exact task's methods out of subclass reach (2026-12-16 probe).
    # The wrapper converts a client/cleanup BaseException inside the
    # task: as a task result, KeyboardInterrupt/SystemExit would be
    # re-raised by asyncio out of the task step and kill the process
    # with the client's secret-bearing message (2026-12-17 probe).
    # Honest Exception and CancelledError pass through unchanged.
    async def _run():
        try:
            return await coro
        except asyncio.CancelledError:
            raise
        except Exception:
            raise
        except BaseException:
            raise _ClientBaseException() from None

    task = asyncio.Task(_run(), loop=loop)
    remaining = deadline - loop.time()
    if remaining <= 0:
        asyncio.Task.cancel(task)
        _abandon(task)
        raise _GateTimeout()
    try:
        done, _ = await asyncio.wait({task}, timeout=remaining)
    except asyncio.CancelledError:
        note_outer_cancellation()  # wait() never raises the task's own
        asyncio.Task.cancel(task)
        _abandon(task)
        raise
    if not any(item is task for item in done):
        asyncio.Task.cancel(task)
        _abandon(task)
        raise _GateTimeout()
    return asyncio.Task.result(task)


async def _close_sync_bounded(ready, deadline, loop):
    """close() an exact coroutine/generator without blocking the gate.

    Its finally can hang synchronously, which no in-loop bound can
    interrupt; run it in a tracked daemon thread and only poll until
    the deadline. Past the deadline the thread is abandoned (tracked
    above), never joined.
    """
    def _close():
        try:
            ready.close()
        except BaseException:
            pass

    thread = threading.Thread(target=_close, daemon=True)
    _ABANDONED_THREADS[:] = [t for t in _ABANDONED_THREADS if t.is_alive()]
    _ABANDONED_THREADS.append(thread)
    try:
        thread.start()
    except BaseException:
        # A failed start must not mask the gate's own verdict with a
        # foreign BaseException; the close simply did not happen.
        return
    while thread.is_alive():
        remaining = deadline - loop.time()
        if remaining <= 0:
            return
        try:
            await asyncio.sleep(min(0.01, remaining))
        except asyncio.CancelledError:
            note_outer_cancellation()  # our own sleep: the caller's
            raise


async def _cleanup_rejected(ready, deadline, loop, entry_cancelling=0):
    """Dispose of a rejected ready value within the remaining budget.

    Every path is bounded by the same deadline as the main await --
    cleanup never receives a fresh full budget -- and type-only: a
    finally/cancel raising driver text must not leak past this gate.
    Outer cancellation propagates; the work is abandoned/tracked.
    """
    try:
        ready_type = type(ready)
        if ready_type is types.CoroutineType \
                or ready_type is types.GeneratorType:
            await _close_sync_bounded(ready, deadline, loop)
        elif _mro_has(ready, asyncio.Task) \
                or _mro_has(ready, asyncio.Future):
            # Unbound cancel: a subclass cancel() can forge, raise
            # driver text, or hang synchronously. Only an exact
            # Task/Future is awaited to settle (a subclass's
            # add_done_callback/__await__ can forge); a subclass is
            # cancelled and abandoned/tracked instead.
            if _mro_has(ready, asyncio.Task):
                asyncio.Task.cancel(ready)
            else:
                asyncio.Future.cancel(ready)
            if ready_type is asyncio.Task or ready_type is asyncio.Future:
                async def _settle():
                    await ready

                try:
                    await _await_until(_settle(), deadline, loop)
                except _GateTimeout:
                    pass
                except asyncio.CancelledError:
                    # The settle task raises the cancellation we just
                    # issued against the rejected task itself; only an
                    # outer cancellation of this gate propagates.
                    if _fresh_cancellation(entry_cancelling):
                        raise
            else:
                _abandon(ready)
        elif ready_type is types.AsyncGeneratorType:
            try:
                await _await_until(ready.aclose(), deadline, loop)
            except _GateTimeout:
                pass
            except asyncio.CancelledError:
                if _fresh_cancellation(entry_cancelling):
                    raise
    except asyncio.CancelledError:
        if _fresh_cancellation(entry_cancelling):
            raise
    except BaseException:
        # Cleanup is disposal, not attestation: a finally/cancel
        # BaseException (converted or direct) must not mask the
        # gate's rejection verdict or leak its message.
        pass


async def ensure_graphiti_ready():
    """
    Ensure Graphiti client is ready and initialized.

    Returns:
        Graphiti instance ready for use
    """
    # Fail closed: a missing/non-callable ensure_ready, a synchronous
    # (non-awaitable) result, or a scalar/container ready value is not
    # readiness. Returning it as if ready would let callers proceed
    # against an uninitialized client or silently skip memory. Factory,
    # attribute, call and await failures are reported type-only: raw
    # driver errors can carry bolt URIs and credentials, and this gate's
    # caller only needs "unavailable", not the driver's text.
    # Cancellation propagates untouched. Snapshot the cancellation
    # count first: only an increase during this call is fresh outer
    # cancellation (a survived earlier one must not let a
    # self-cancelling client forge it, nor reject an honest graph).
    current = asyncio.current_task()
    entry_cancelling = cancel_requests(current) if current is not None else 0
    try:
        client = get_graphiti_client()
        ensure_ready = (
            getattr(client, "ensure_ready", None) if client is not None else None
        )
        pending = ensure_ready() if callable(ensure_ready) else None
    except BaseException:
        # Sync surface, no await point: a factory/descriptor/call
        # KeyboardInterrupt/SystemExit/custom BaseException escaped
        # verbatim with its secret-bearing message, bypassing every
        # caller's except Exception (2026-12-17 probe).
        raise RuntimeError("Graphiti client unavailable") from None
    if pending is None:
        raise RuntimeError("Graphiti client unavailable")
    # Only a real coroutine may be awaited: a custom awaitable whose
    # __await__ blocks hangs startup past every bound wait_for
    # promises (2026-12-16 probe). A sync ensure_ready returning a
    # coroutine stays legal (existing contract); its synchronous
    # phase cannot be bounded in-loop and remains a documented
    # residual for foreign clients.
    if type(pending) is not types.CoroutineType:
        raise RuntimeError("Graphiti client did not become ready")
    # A garbage bound (nan/inf/negative/huge/foreign type) fails
    # closed instead of hanging or attesting unbounded.
    bound = _READY_TIMEOUT_SECONDS
    if (type(bound) is not int and type(bound) is not float) \
            or not math.isfinite(bound) or not 0 < bound <= 3600:
        loop = asyncio.get_running_loop()
        try:
            await _close_sync_bounded(pending, loop.time(), loop)
        except asyncio.CancelledError:
            if _fresh_cancellation(entry_cancelling):
                raise
        except BaseException:
            pass
        raise RuntimeError("Graphiti client did not become ready")
    loop = asyncio.get_running_loop()
    started = loop.time()
    deadline = started + bound
    try:
        ready = await _await_until(pending, deadline, loop)
    except _GateTimeout:
        raise TimeoutError(
            "Graphiti client did not become ready in time"
        ) from None
    except asyncio.CancelledError:
        # Outer cancellation propagates; a client cancelling itself
        # is its failure, not the caller's cancellation. Only a
        # cancellation requested during this call is outer.
        if _fresh_cancellation(entry_cancelling):
            raise
        raise RuntimeError("Graphiti client did not become ready") from None
    except Exception:
        # Includes a client-raised TimeoutError and a converted
        # client BaseException inside the budget: that is the
        # client's failure, not this gate timing out. A fresh outer
        # cancellation the client suppressed still propagates.
        if _fresh_cancellation(entry_cancelling):
            raise asyncio.CancelledError() from None
        raise RuntimeError("Graphiti client did not become ready") from None
    if _fresh_cancellation(entry_cancelling):
        if ready is not None:
            await _cleanup_rejected(
                ready, deadline, loop, entry_cancelling)
        raise asyncio.CancelledError()
    if loop.time() > deadline:
        if ready is not None:
            await _cleanup_rejected(
                ready, deadline, loop, entry_cancelling)
        raise TimeoutError(
            "Graphiti client did not become ready in time") from None
    try:
        rejected = ready is None or _is_not_a_graph(ready) \
            or _is_awaitable_real(ready)
    except BaseException:
        rejected = True  # fail closed, type-only
    if rejected:
        if ready is not None:
            await _cleanup_rejected(
                ready, deadline, loop, entry_cancelling)
        if _fresh_cancellation(entry_cancelling):
            raise asyncio.CancelledError()
        raise RuntimeError("Graphiti client did not become ready")
    return ready
