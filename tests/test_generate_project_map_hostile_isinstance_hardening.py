"""Hostile __class__ guards for scripts/generate_project_map (2026-12-17).

The script mirrors core.text_utils safe_type_name/safe_stderr_print but
had kept raw isinstance + except-Exception: a hostile __class__
property raising KeyboardInterrupt/SystemExit (secret in the message)
escaped safe_type_name and the AST visitors verbatim, a
__class__=type/FunctionDef/Module spoof attested a forged type name,
method and top-level function, and ast.get_docstring's own isinstance
on a forged body head escaped past the method filter (probe 9/15).
Classify by real type; honest subclasses/nodes still pass.
"""
import ast
import importlib.util
import io
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "gpm_hostile", ROOT / "scripts" / "generate_project_map.py")
gpm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpm)

SECRET = "SECRET-XYZ"


def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()


def test_safe_type_name_hostile_class_never_escapes():
    for exc in (RuntimeError, KeyboardInterrupt, SystemExit):
        assert gpm.safe_type_name(_hostile(exc)) == "H"


def test_safe_type_name_spoof_type_attests_real_type():
    class SpoofType:
        __class__ = type
        __name__ = "ForgedType"
    assert gpm.safe_type_name(SpoofType()) == "SpoofType"
    assert gpm.safe_type_name(ValueError) == "ValueError"
    assert gpm.safe_type_name(ValueError()) == "ValueError"


def _stderr_of(obj):
    old = sys.stderr
    sys.stderr = io.StringIO()
    try:
        gpm.safe_stderr_print(obj)
        return sys.stderr.getvalue()
    finally:
        sys.stderr = old


def test_safe_stderr_print_spoof_str_not_dropped():
    class SpoofStr:
        __class__ = str
        def __str__(self):
            return "spoof-line"
    assert _stderr_of(SpoofStr()) == "spoof-line\n"

    class HonestStr(str):
        pass
    assert _stderr_of(HonestStr("real-line")) == "real-line\n"
    assert SECRET not in _stderr_of(_hostile(KeyboardInterrupt))


def _analyzer():
    a = gpm.ProjectAnalyzer(ROOT / "core" / "x.py", ROOT)
    a.generic_visit = lambda node: None
    return a


def _args():
    return ast.arguments(posonlyargs=[], args=[], kwonlyargs=[],
                         kw_defaults=[], defaults=[])


def test_visit_classdef_spoof_and_hostile_methods_attest_nothing():
    class FakeMethod:
        __class__ = ast.FunctionDef
        name = "forged_method"
    for body in ([FakeMethod()], [_hostile(KeyboardInterrupt)]):
        a = _analyzer()
        a.visit_ClassDef(ast.ClassDef(
            name="C", bases=[], keywords=[], body=body,
            decorator_list=[]))
        assert a.summary["classes"][0]["methods"] == []
        assert a.summary["classes"][0]["description"] == ""


def test_visit_classdef_honest_method_and_docstring_still_read():
    a = _analyzer()
    doc = ast.Expr(value=ast.Constant(value="class doc"))
    real = ast.FunctionDef(name="real_m", args=_args(), body=[],
                           decorator_list=[])
    a.visit_ClassDef(ast.ClassDef(
        name="C", bases=[], keywords=[], body=[doc, real],
        decorator_list=[]))
    assert a.summary["classes"][0]["methods"] == ["real_m"]
    assert a.summary["classes"][0]["description"] == "class doc"


def test_visit_functiondef_spoof_and_hostile_parent_attest_nothing():
    class SpoofModule:
        __class__ = ast.Module
    for parent in (SpoofModule(), _hostile(SystemExit)):
        a = _analyzer()
        node = ast.FunctionDef(name="f", args=_args(), body=[],
                               decorator_list=[])
        node.parent = parent
        a.visit_FunctionDef(node)
        assert a.summary["functions"] == []


def test_visit_functiondef_honest_parent_still_read():
    a = _analyzer()
    node = ast.FunctionDef(name="f", args=_args(), body=[],
                           decorator_list=[])
    node.parent = ast.Module(body=[], type_ignores=[])
    a.visit_FunctionDef(node)
    assert [x["name"] for x in a.summary["functions"]] == ["f"]


def test_safe_docstring_forged_head_attests_nothing():
    node = ast.Module(body=[_hostile(SystemExit)], type_ignores=[])
    assert gpm._safe_docstring(node) == ""
    honest = ast.parse('"""mod doc"""\nx = 1\n')
    assert gpm._safe_docstring(honest) == "mod doc"
