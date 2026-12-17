"""Bootstrap non-graph categories, wave: CLI/logging/test/debug machinery.

Argument/optparse parsers (beside the already-refused argparse
Namespace), email parsers/policy, logging LogRecord/Formatter/Filter
(beside the already-refused Logger/Handler), unittest
result/loader/runner, doctest finder/parser, pdb/bdb debugger
machinery, cProfile/timeit/dis, pprint/reprlib/textwrap/string
formatters, difflib Differ (beside SequenceMatcher), gettext
translations, cmd.Cmd and venv.EnvBuilder attested as the ready
graph (2026-12-16 probe, run twice identical: 28 holes of 34;
argparse Action, LoggerAdapter, TestSuite/TestCase were already
refused, SimpleNamespace control stays legal). pdb.Pdb rides on
bdb.Bdb + cmd.Cmd, GNUTranslations on NullTranslations.
"""
import argparse
import bdb
import cmd
import cProfile
import difflib
import dis
import doctest
import email.parser
import email.policy
import gettext
import io
import logging
import optparse
import pdb
import pprint
import reprlib
import string
import textwrap
import timeit
import types
import unittest
import venv

import pytest

from core import bootstrap
from core.bootstrap import _is_not_a_graph

NON_GRAPHS = [
    argparse.ArgumentParser(),
    optparse.OptionParser(),
    email.parser.Parser(),
    email.parser.BytesParser(),
    email.policy.default,
    email.policy.EmailPolicy(),
    logging.LogRecord("n", logging.INFO, "p", 1, "m", (), None),
    logging.Formatter(),
    logging.Filter(),
    unittest.TestResult(),
    unittest.TestLoader(),
    unittest.TextTestRunner(stream=io.StringIO()),
    doctest.DocTestFinder(),
    doctest.DocTestParser(),
    pdb.Pdb(stdin=io.StringIO(), stdout=io.StringIO()),
    bdb.Bdb(),
    bdb.Breakpoint("f.py", 1),
    cProfile.Profile(),
    timeit.Timer("pass"),
    dis.Bytecode(lambda: None),
    pprint.PrettyPrinter(stream=io.StringIO()),
    reprlib.Repr(),
    textwrap.TextWrapper(),
    string.Formatter(),
    difflib.Differ(),
    gettext.NullTranslations(),
    cmd.Cmd(stdin=io.StringIO(), stdout=io.StringIO()),
    venv.EnvBuilder(),
]


@pytest.mark.parametrize("obj", NON_GRAPHS,
                         ids=lambda o: type(o).__name__)
def test_cli_logging_test_objects_are_not_a_graph(obj):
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
