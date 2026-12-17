"""Build a bounded, deterministic map of this project's Python modules.

Read-only over the tree: symlinked files/directories are never followed
(a link must not pull outside code into the map), oversized files are
skipped and counted honestly, and docstrings/item lists are capped so a
single module cannot blow up the manifest that consumes this map.
"""
import argparse
import re
import ast
import json
import logging
import os
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict

# Mirror of core.text_utils.safe_type_name: standalone script (no core
# import), pinned by tests/test_outer_type_name_log_forging_hardening.py.
_SAFE_TYPE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,127}")


def _real_isinstance(value, types) -> bool:
    # isinstance consults the instance's __class__ attribute, so a
    # hostile property raising KeyboardInterrupt/SystemExit (secret in
    # the message) escaped safe_type_name's old except-Exception and
    # the AST visitors verbatim, and a __class__=type/FunctionDef/
    # Module spoof attested a forged type name, method and top-level
    # function (probed 2026-12-17: 9/15 holes). Classify by real type;
    # honest subclasses still pass. Mirror of core.text_utils._is_real.
    return issubclass(type(value), types)


def safe_type_name(value) -> str:
    try:
        name = value.__name__ if _real_isinstance(value, type) \
            else type(value).__name__
    except BaseException:
        return "object"
    if type(name) is not str or not _SAFE_TYPE_NAME.fullmatch(name):
        return "object"
    return name


def safe_stderr_print(text) -> None:
    # Mirror of core.text_utils.safe_stderr_print: standalone script
    # (no core import). Best-effort stderr line for error paths; a
    # broken/hostile sys.stderr must not mask the real error or the
    # intended exit code (2026-12-17 probe, scripts guards 216/216).
    # Only the real stored characters of a str are attested (a str
    # subclass overriding __str__/__format__ forged a fake record
    # carrying a secret), and the line is capped so a huge error
    # cannot flood stderr (probed 2026-12-17: mirrors 6/9 holes,
    # forged record + 5M chars passed through).
    try:
        if _real_isinstance(text, str):
            if type(text) is not str:
                text = str.__getitem__(text, slice(None))
        else:
            # str() of a non-str can itself return a str subclass
            # overriding __str__/__len__ (probed 2026-12-17: forged
            # record + lying-len flood, 8/36) -- rebuild plain too.
            text = str(text)
            if type(text) is not str:
                text = str.__getitem__(text, slice(None))
        if len(text) > 65536:
            text = (text[:65536]
                    + f"...[truncated {len(text) - 65536} chars]")
        print(text, file=sys.stderr)
    except BaseException:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, 15/15 viz+project-map raw
    # sites) escaped verbatim with its message -- losing the whole
    # project map at the first bad module and crashing main() after
    # the map was already written. Mirror of the core guard
    # (core.embeddings); standalone script, no core import. Sync
    # call, no await point: no genuine cancellation is swallowed.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001 - log never masks outcome
        pass

IGNORE_DIRS = {
    "__pycache__", ".git", ".venv", "venv", "env", "node_modules",
    ".cursor", "neo4j", "static", "tests", "benchmarks", "migrations",
    "agent-tools", "terminals",
}
TOP_PACKAGES = {"core", "knowledge", "queries", "layers", "experience",
                "visualization", "api"}
PRIORITY_FILES = {"main", "app", "simple_chat_agent"}
priority_files = PRIORITY_FILES  # back-compat name

MAX_FILES = 5000
MAX_FILE_BYTES = 1 << 20
MAX_DOC_CHARS = 2000
MAX_ITEMS = 500


# Glyphs that render blank or as nothing yet carry visible categories
# (U+2800 is So, U+3164 is Lo): category checks alone attest them.
_BLANK_GLYPHS = frozenset(
    "\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e\u200b\u200c"
    "\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2060\u2061"
    "\u2062\u2063\u2064\u206a\u206b\u206c\u206d\u206e\u206f\u2800\u303f"
    "\u3164\ufe00\ufe01\ufe02\ufe03\ufe04\ufe05\ufe06\ufe07"
    "\ufe08\ufe09\ufe0a\ufe0b\ufe0c\ufe0d\ufe0e\ufe0f\ufeff"
    "\uffa0\ufff9\ufffa\ufffb\ufffc\U00013441\U00013442\U0001d159")
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))


# Mirror of core.text_utils.MC_VIRAMA_GLYPHS (16): this module is
# standalone (no core import), so the set is copied in full and
# pinned by tests/test_mc_virama_outer_layers_hardening.py.
_MC_VIRAMAS = frozenset(
    "\ua953\ua9c0\u1b44\U000111c0\U00011235\U0001134d\U000116b6\U0001193d"
    "\U0001d165\U0001d16d\u1715\u1734\u1baa\u1bf2\u1bf3\U00011f41"
)


def _is_invisible(ch: str) -> bool:
    if ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS or ch in _FORMAT_MN:
        return True
    code = ord(ch)
    if 0xFE00 <= code <= 0xFE0F or 0xE0100 <= code <= 0xE01EF:
        return True  # variation selectors
    return unicodedata.category(ch) in ("Cc", "Cf", "Co", "Cn", "Cs", "Me")


def _has_visible(text: str) -> bool:
    return any(not _is_invisible(ch)
               and unicodedata.category(ch)[0] in "LNSP" for ch in text)


def _clean_doc(text: str, truncated: list = None) -> str:
    kept = [ch for ch in text
            if ch in "\n\t" or not _is_invisible(ch)]
    cleaned = "".join(kept).strip()
    if not _has_visible(cleaned):
        return ""
    if len(cleaned) > MAX_DOC_CHARS and truncated is not None:
        truncated[0] += 1
    return cleaned[:MAX_DOC_CHARS]


def _dirty_path_part(part: str) -> bool:
    """A path component that would mint a twin module identity: invisible
    glyphs render as the honest name, compatibility spellings fold to it."""
    if any(_is_invisible(ch) for ch in part):
        return True
    return unicodedata.normalize("NFKC", part) != part


# Visual-twin skeleton: mirror of core.access_gate._identity_key's
# Cyrillic/Greek + same-script tables (standalone script, no core
# import), plus NFKC. The central rare-glyph registry is deliberately
# not copied, so exotic-script twins may pass here — a named residual.
# A lone homoglyph name is honest (a Cyrillic module may be real);
# only a collision — two distinct spellings of one visual identity in
# the same tree — is ambiguous, and then neither spelling is attested.
_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_SKELETON_UPPER = str.maketrans({
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _twin_key(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_SKELETON_UPPER) \
        .casefold().translate(_SKELETON).translate(_SAME_SCRIPT)


def _safe_docstring(node) -> str:
    # ast.get_docstring isinstance-checks body[0] itself, so a hostile
    # __class__ on a forged first body element escaped verbatim past
    # the _real_isinstance method filter (probed 2026-12-17). Only a
    # real Expr(Constant(plain str)) head is handed to it; anything
    # else attests no docstring.
    try:
        body = node.body
        if not _real_isinstance(body, (list, tuple)) or not body:
            return ""
        first = (list if _real_isinstance(body, list) else tuple) \
            .__getitem__(body, 0)
        if not _real_isinstance(first, ast.Expr):
            return ""
        value = first.value
        if not _real_isinstance(value, ast.Constant) \
                or type(value.value) is not str:
            return ""
    except BaseException:
        return ""
    return ast.get_docstring(node) or ""


class ProjectAnalyzer(ast.NodeVisitor):
    def __init__(self, file_path: Path, root_path: Path):
        self.file_path = file_path
        self.root_path = root_path
        self.module_name = ".".join(
            file_path.relative_to(root_path).with_suffix("").parts)
        self.summary = {
            "path": str(file_path.relative_to(root_path)),
            "module": self.module_name,
            "description": "",
            "classes": [],
            "functions": [],
            "dependencies": [],
        }
        self._deps = set()
        self.truncated = [0]

    def visit_Module(self, node):
        self.summary["description"] = _clean_doc(
            _safe_docstring(node), self.truncated)
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        if len(self.summary["classes"]) >= MAX_ITEMS:
            self.truncated[0] += 1
        else:
            methods = [n.name for n in node.body
                       if _real_isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            if len(methods) > MAX_ITEMS:
                self.truncated[0] += len(methods) - MAX_ITEMS
            self.summary["classes"].append({
                "name": node.name,
                "methods": methods[:MAX_ITEMS],
                "description": _clean_doc(_safe_docstring(node),
                                          self.truncated),
            })
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if _real_isinstance(getattr(node, "parent", None), ast.Module):
            if len(self.summary["functions"]) >= MAX_ITEMS:
                self.truncated[0] += 1
            else:
                self.summary["functions"].append({
                    "name": node.name,
                    "description": _clean_doc(_safe_docstring(node),
                                          self.truncated),
                })
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node):
        self.visit_FunctionDef(node)

    def visit_Import(self, node):
        for alias in node.names:
            self._add_dependency(alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.level:
            parts = self.module_name.split(".")
            base = ".".join(parts[:max(0, len(parts) - node.level)])
            if node.module:
                self._add_dependency(f"{base}.{node.module}" if base else node.module)
            else:  # from . import x, y
                for alias in node.names:
                    self._add_dependency(f"{base}.{alias.name}" if base else alias.name)
        elif node.module:
            self._add_dependency(node.module)
        self.generic_visit(node)

    def _add_dependency(self, name: str):
        if name.split(".")[0] not in TOP_PACKAGES and name not in PRIORITY_FILES:
            return
        if name == self.module_name or name in self._deps:
            return
        if len(self.summary["dependencies"]) >= MAX_ITEMS:
            self.truncated[0] += 1
            return
        self._deps.add(name)
        self.summary["dependencies"].append(name)


def _collect_py_files(root_path: Path, limit=None):
    """Sorted .py files; ignore dirs match relative parts only, so a root
    that itself lives under e.g. ``tests/`` still maps fully.

    With ``limit``, at most that many paths are stored (a huge tree
    must not blow up memory before the cap applies); the rest are
    counted, not stored, and returned as the overflow count. Walk
    order is unchanged, so the stored prefix is the same one an
    uncapped collect-then-slice would have kept."""
    found = []
    overflow = 0
    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in IGNORE_DIRS
            and not os.path.islink(os.path.join(dirpath, d)))
        for name in sorted(filenames):
            if name.endswith(".py"):
                if limit is None or len(found) < limit:
                    found.append(Path(dirpath) / name)
                else:
                    overflow += 1
    return found, overflow


def analyze_project(root_path: Path) -> Dict[str, Any]:
    root_path = Path(root_path)
    if not root_path.is_dir():
        # An empty map for a missing/file root would attest completeness
        # of a tree that was never read.
        raise ValueError(f"project root is not a directory: {root_path}")
    project_map: Dict[str, Any] = {
        "project_name": "Graphiti Fractal (Mark)",
        "version": "2.0.0",
        "structure": [],
        "skipped_files": 0,
        "truncated_items": 0,
    }
    py_files, overflow = _collect_py_files(root_path, limit=MAX_FILES)
    project_map["skipped_files"] += overflow

    # Skeleton-twin collisions: distinct spellings of one visual module
    # identity (сore/access_gate.py beside core/access_gate.py,
    # too1.py beside tool.py) must not both be attested — a reader
    # cannot tell which is the honest module, so neither is mapped
    # and both are counted as skipped. A lone homoglyph name with no
    # twin in the tree stays mapped verbatim.
    twin_groups = {}
    for file_path in py_files:
        rel = str(file_path.relative_to(root_path))
        twin_groups.setdefault(_twin_key(rel), set()).add(rel)
    twin_paths = {rel for rels in twin_groups.values() if len(rels) > 1
                  for rel in rels}

    for file_path in py_files:
        if str(file_path.relative_to(root_path)) in twin_paths:
            project_map["skipped_files"] += 1
            continue
        try:
            rel_parts = file_path.relative_to(root_path).parts
            if (file_path.is_symlink()
                    or file_path.stat().st_size > MAX_FILE_BYTES
                    or any(_dirty_path_part(part) for part in rel_parts)):
                project_map["skipped_files"] += 1
                continue
            tree = ast.parse(file_path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                for child in ast.iter_child_nodes(node):
                    child.parent = node
            analyzer = ProjectAnalyzer(file_path, root_path)
            analyzer.visit(tree)
            project_map["truncated_items"] += analyzer.truncated[0]
            project_map["structure"].append(analyzer.summary)
        except Exception as e:  # one bad module must not lose the whole map
            project_map["skipped_files"] += 1
            _safe_log("error", "Error analyzing %s: %s", file_path, safe_type_name(e))
    return project_map


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Map this project's Python modules", allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=None,
                        help="default: <root>/project_structure.json")
    args = parser.parse_args()
    output_file = args.output or (args.root / "project_structure.json")
    if output_file.is_symlink():
        parser.error("refusing to write through a symlinked output path")
    if output_file.suffix == ".py":
        parser.error("refusing to overwrite a Python source file")
    if output_file.exists() and args.root.is_dir():
        for source in _collect_py_files(args.root)[0]:
            try:
                if os.path.samefile(output_file, source):
                    parser.error(
                        "refusing to overwrite a Python source file")
            except OSError:
                continue
    result = analyze_project(args.root)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    _safe_log("info", "Analysis complete: %d modules, %d skipped -> %s",
                len(result["structure"]), result["skipped_files"], output_file)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # main.py mirror: genuine Ctrl-C and a forged interrupt with a
        # secret-bearing message both end here, message never printed.
        safe_stderr_print("Interrupted")
        raise SystemExit(130) from None
    except SystemExit as exc:
        # Numeric/None exit is intentional; a string/object code is
        # printed by the interpreter verbatim -- a forged
        # SystemExit(secret) must not leak through the guard.
        if exc.code is None or type(exc.code) is int:
            raise
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
    except BaseException as exc:  # noqa: BLE001 - no traceback: may embed credentials
        # Exception plus any custom BaseException subclass forged
        # driver/record code raises past an except-Exception guard.
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
