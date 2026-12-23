"""Bootstrap non-graph categories, wave: value/machinery leftovers.

plistlib UID, RobotFileParser, tarfile TarInfo, ElementTree QName,
email Address/Group, contextvars Token, ctypes library loader,
typing TypeAliasType, enum auto/member/nonmember, dataclass params,
argparse help formatters/argument groups, logging format styles and
PlaceHolder, mock sentinel objects, doctest Example/DocTest/checker/
runners and ssl SSLObject attested as the ready graph (2026-12-17
probe, run twice identical: 26 real holes of 56 objects, plus 6 extra
spellings; wsgiref Headers, ctypes pointer, mock call/NonCallableMock/
AsyncMock/PropertyMock, os DirEntry/stat_result/environ, HTTPResponse,
email Message/EmailMessage, UserDict/UserList/UserString/ChainMap/
Counter, SimpleCookie/Morsel, ConfigParser/SectionProxy, mailbox
messages, typing Any/Optional/Annotated/Literal/List[int], list[int]
and HeaderRegistry were already refused, SimpleNamespace and a plain
dataclass instance stay legal as honest duck-typed stand-ins). Base
classes cover the spellings: RawText/ArgumentDefaults/MetavarType
formatters via argparse.HelpFormatter, mutually-exclusive group via
argparse._ArgumentGroup, StrFormat/StringTemplate styles via
logging.PercentStyle, DebugRunner via doctest.DocTestRunner, pydll
via ctypes.LibraryLoader.
"""
import argparse
import contextvars
import ctypes
import dataclasses
import doctest
import email.headerregistry
import enum
import logging
import plistlib
import ssl
import sys
import tarfile
import types
import typing
import unittest.mock
import urllib.robotparser
import xml.etree.ElementTree

import pytest

from core import bootstrap
from core.bootstrap import _is_not_a_graph


@dataclasses.dataclass
class _StandIn:
    name: str = "real-graph"


_cv = contextvars.ContextVar("probe")
_parser = argparse.ArgumentParser()
_address = email.headerregistry.Address("A", "a", "example.com")

NON_GRAPHS = [
    plistlib.UID(1),
    urllib.robotparser.RobotFileParser(),
    tarfile.TarInfo("x"),
    xml.etree.ElementTree.QName("urn:x", "y"),
    _address,
    email.headerregistry.Group("g", (_address,)),
    _cv.set(1),
    ctypes.cdll,
    ctypes.pydll,
    enum.auto(),
    _StandIn.__dataclass_params__,
    argparse.HelpFormatter("prog"),
    argparse.RawTextHelpFormatter("prog"),
    argparse.ArgumentDefaultsHelpFormatter("prog"),
    argparse.MetavarTypeHelpFormatter("prog"),
    _parser.add_argument_group("g"),
    _parser.add_mutually_exclusive_group(),
    logging.PercentStyle("{msg}"),
    logging.StrFormatStyle("{msg}"),
    logging.StringTemplateStyle("$msg"),
    logging.PlaceHolder(logging.getLogger("x.y")),
    unittest.mock.sentinel,
    unittest.mock.sentinel.foo,
    doctest.Example("1+1", "2"),
    doctest.DocTest([], {}, "n", "f", 0, ""),
    doctest.OutputChecker(),
    doctest.DocTestRunner(),
    doctest.DebugRunner(),
    ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).wrap_bio(
        ssl.MemoryBIO(), ssl.MemoryBIO()),
]
if sys.version_info >= (3, 11):  # the types do not exist before it
    NON_GRAPHS += [
        enum.member(1),
        enum.nonmember(1),
    ]
if sys.version_info >= (3, 12):  # the types do not exist before it
    NON_GRAPHS += [
        typing.TypeAliasType("X", int),
    ]


@pytest.mark.parametrize("obj", NON_GRAPHS,
                         ids=lambda o: type(o).__name__)
def test_value_machinery_objects_are_not_a_graph(obj):
    assert _is_not_a_graph(obj) is True


def test_honest_stand_ins_stay_legal():
    assert _is_not_a_graph(types.SimpleNamespace()) is False
    assert _is_not_a_graph(_StandIn()) is False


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
