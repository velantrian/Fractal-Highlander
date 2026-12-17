"""safe_graphiti hostile-logger must never mask validation/filter outcomes.

Probed 2026-12-17 (HOLES=20/40, twice identical): all nine raw logger
calls in core/safe_graphiti.py let a hostile/broken logger raising
KeyboardInterrupt/SystemExit/custom BaseException/RuntimeError/
CancelledError escape verbatim with its message -- replacing the
degraded-error filter result and the malformed-results accounting,
and warning sites inside the validation try reclassified a plain
drop as errored. All sites now go through _safe_log, mirroring
core.memory_ops/core.task_registry. The logger call is sync with no
await point, so no genuine cancellation is swallowed.
"""
import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import safe_graphiti as sg


class Boom(BaseException):
    pass


EXCS = [KeyboardInterrupt, SystemExit, Boom, RuntimeError,
        asyncio.CancelledError]
SECRET = "SECRET_LOGGER_XYZ"


class Hostile:
    def __init__(self, exc, only):
        self.exc = exc
        self.only = only
        self.calls = []

    def _go(self, level, *args, **kwargs):
        self.calls.append(level)
        if level == self.only:
            raise self.exc(SECRET)

    def debug(self, *a, **k):
        self._go("debug", *a, **k)

    def info(self, *a, **k):
        self._go("info", *a, **k)

    def warning(self, *a, **k):
        self._go("warning", *a, **k)

    def error(self, *a, **k):
        self._go("error", *a, **k)


@pytest.mark.parametrize("exc", EXCS)
def test_entity_missing_fields_drop_stands(monkeypatch, exc):
    monkeypatch.setattr(sg, "logger", Hostile(exc, only="warning"))
    assert sg.safe_entity({"uuid": "", "name": ""}) is None


@pytest.mark.parametrize("exc", EXCS)
def test_entity_invalid_node_type_drop_stands(monkeypatch, exc):
    monkeypatch.setattr(sg, "logger", Hostile(exc, only="warning"))
    assert sg.safe_entity(
        {"uuid": "u1", "name": "N", "node_type": 123}) is None


@pytest.mark.parametrize("exc", EXCS)
def test_edge_missing_fields_drop_stands(monkeypatch, exc):
    monkeypatch.setattr(sg, "logger", Hostile(exc, only="warning"))
    assert sg.safe_edge({"source_node_uuid": "",
                         "target_node_uuid": "",
                         "relationship_type": ""}) is None


@pytest.mark.parametrize("exc", EXCS)
def test_entity_validation_error_logger(monkeypatch, exc):
    class Evil:
        @property
        def uuid(self):
            raise Boom("provider")

    monkeypatch.setattr(sg, "logger", Hostile(exc, only="error"))
    assert sg.safe_entity(Evil()) is None


@pytest.mark.parametrize("exc", EXCS)
def test_edge_validation_error_logger(monkeypatch, exc):
    class Evil:
        @property
        def source_node_uuid(self):
            raise Boom("provider")

    monkeypatch.setattr(sg, "logger", Hostile(exc, only="error"))
    assert sg.safe_edge(Evil()) is None


@pytest.mark.parametrize("exc", EXCS)
def test_filter_malformed_results_accounting_stands(monkeypatch, exc):
    monkeypatch.setattr(sg, "logger", Hostile(exc, only="error"))
    result = sg.filter_graphiti_results(None)
    assert result["status"] == sg.FILTER_DEGRADED_ERROR
    assert result["errored_entities"] == 1
    assert result["errored_edges"] == 1


@pytest.mark.parametrize("exc", EXCS)
def test_filter_property_error_accounting_stands(monkeypatch, exc):
    class EvilRes:
        @property
        def extracted_entities(self):
            raise Boom("provider")

        @property
        def extracted_edges(self):
            raise Boom("provider")

    monkeypatch.setattr(sg, "logger", Hostile(exc, only="error"))
    result = sg.filter_graphiti_results(EvilRes())
    assert result["status"] == sg.FILTER_DEGRADED_ERROR
    assert result["errored_entities"] == 1
    assert result["errored_edges"] == 1


@pytest.mark.parametrize("exc", EXCS)
def test_filter_drop_not_reclassified_as_errored(monkeypatch, exc):
    # Hostile warning everywhere, including the final dropped-summary:
    # a plain drop stays PARTIAL with errored=0, never escapes.
    monkeypatch.setattr(sg, "logger", Hostile(exc, only="warning"))
    result = sg.filter_graphiti_results(SimpleNamespace(
        extracted_entities=[{"uuid": "", "name": ""}],
        extracted_edges=[{"source_node_uuid": "",
                          "target_node_uuid": "",
                          "relationship_type": ""}]))
    assert result["status"] == sg.FILTER_PARTIAL
    assert result["dropped_entities"] == 1
    assert result["dropped_edges"] == 1
    assert result["errored_entities"] == 0
    assert result["errored_edges"] == 0


def test_honest_logger_still_called(monkeypatch):
    calls = []

    class Honest:
        def warning(self, *a, **k):
            calls.append(("warning", a))

        def error(self, *a, **k):
            calls.append(("error", a))

    monkeypatch.setattr(sg, "logger", Honest())
    assert sg.safe_entity({"uuid": "", "name": ""}) is None
    assert calls and calls[0][0] == "warning"


def test_no_raw_logger_calls_left():
    tree = ast.parse(Path(sg.__file__).read_text())
    raw = [node for node in ast.walk(tree)
           if isinstance(node, ast.Call)
           and isinstance(node.func, ast.Attribute)
           and isinstance(node.func.value, ast.Name)
           and node.func.value.id == "logger"]
    assert raw == []
