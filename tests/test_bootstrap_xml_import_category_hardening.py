"""Bootstrap non-graph categories, wave: XML/import/misc machinery.

SAX handlers/readers, expat parser, DOM nodes, XDR codecs, module
finder, interactive interpreter/console, import loaders/finders/spec,
mimetypes/netrc, email generator/header/charset, tokenize/ast/
symtable/trace inspectors, tracemalloc snapshot, pydoc renderers,
logging Filterer/Manager (Logger rides on Filterer) and a warnings
WarningMessage attested as the ready graph (2026-12-16 probe, run
twice identical: 33 real holes of 46 objects; codeop.Compile,
pkgutil.ModuleInfo, mailbox message, http.cookies, locale.Error,
pydoc.Helper and logging.StreamHandler were already refused,
SimpleNamespace control stays legal). XMLGenerator rides on
ContentHandler, XMLFilterBase/ExpatParser on XMLReader,
NodeTransformer on NodeVisitor, BytesGenerator on Generator,
TextDoc/HTMLDoc on pydoc.Doc, InteractiveConsole on
InteractiveInterpreter, minidom.Document on xml.dom.Node.
"""
import ast
import code
import email.charset
import email.generator
import email.header
import importlib.machinery
import inspect
import io
import logging
import mimetypes
import modulefinder
import netrc
import pydoc
import symtable
import sys
import tokenize
import trace
import tracemalloc
import types
import warnings
import xdrlib
import xml.dom
import xml.dom.minidom
import xml.parsers.expat
import xml.sax.expatreader
import xml.sax.handler
import xml.sax.saxutils
import xml.sax.xmlreader

import pytest

from core import bootstrap
from core.bootstrap import _is_not_a_graph

NON_GRAPHS = [
    xml.sax.handler.ContentHandler(),
    xml.sax.handler.ErrorHandler(),
    xml.sax.handler.EntityResolver(),
    xml.sax.handler.DTDHandler(),
    xml.sax.saxutils.XMLGenerator(io.StringIO()),
    xml.sax.saxutils.XMLFilterBase(),
    xml.sax.xmlreader.XMLReader(),
    xml.sax.xmlreader.IncrementalParser(),
    xml.sax.expatreader.ExpatParser(),
    xml.parsers.expat.ParserCreate(),
    xml.dom.Node(),
    xml.dom.minidom.Document(),
    xdrlib.Packer(),
    xdrlib.Unpacker(b""),
    modulefinder.ModuleFinder(),
    code.InteractiveInterpreter(),
    code.InteractiveConsole(),
    importlib.machinery.SourceFileLoader("m", "/tmp/m.py"),
    importlib.machinery.SourcelessFileLoader("m", "/tmp/m.pyc"),
    importlib.machinery.ExtensionFileLoader("m", "/tmp/m.so"),
    importlib.machinery.FileFinder("/tmp"),
    importlib.machinery.BuiltinImporter(),
    importlib.machinery.FrozenImporter(),
    importlib.machinery.PathFinder(),
    importlib.machinery.WindowsRegistryFinder(),
    importlib.machinery.ModuleSpec("m", None),
    mimetypes.MimeTypes(),
    netrc.netrc.__new__(netrc.netrc),
    email.generator.Generator(io.StringIO()),
    email.generator.BytesGenerator(io.BytesIO()),
    email.header.Header("x"),
    email.charset.Charset("utf-8"),
    tokenize.Untokenizer(),
    ast.NodeVisitor(),
    ast.NodeTransformer(),
    symtable.symtable("x=1", "<t>", "exec"),
    trace.Trace(),
    tracemalloc.Snapshot.__new__(tracemalloc.Snapshot),
    inspect.BlockFinder(),
    pydoc.Doc(),
    pydoc.TextDoc(),
    pydoc.HTMLDoc(),
    logging.Filterer(),
    logging.Manager(logging.getLogger()),
    warnings.WarningMessage(UserWarning("x"), UserWarning, "f", 1),
]
if sys.version_info >= (3, 11):  # the types do not exist before it
    NON_GRAPHS += [
        importlib.machinery.NamespaceLoader("m", ["/tmp"], None),
    ]


@pytest.mark.parametrize("obj", NON_GRAPHS,
                         ids=lambda o: type(o).__name__)
def test_xml_import_objects_are_not_a_graph(obj):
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
