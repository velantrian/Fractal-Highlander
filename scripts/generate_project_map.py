"""Build a bounded, deterministic map of this project's Python modules.

Read-only over the tree: symlinked files/directories are never followed
(a link must not pull outside code into the map), oversized files are
skipped and counted honestly, and docstrings/item lists are capped so a
single module cannot blow up the manifest that consumes this map.
"""
import argparse
import ast
import json
import logging
import os
import unicodedata
from pathlib import Path
from typing import Any, Dict

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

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


def _clean_doc(text: str) -> str:
    kept = [ch for ch in text
            if ch in "\n\t" or unicodedata.category(ch) not in ("Cc", "Cf")]
    return "".join(kept).strip()[:MAX_DOC_CHARS]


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

    def visit_Module(self, node):
        self.summary["description"] = _clean_doc(ast.get_docstring(node) or "")
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        if len(self.summary["classes"]) < MAX_ITEMS:
            methods = [n.name for n in node.body
                       if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
            self.summary["classes"].append({
                "name": node.name,
                "methods": methods[:MAX_ITEMS],
                "description": _clean_doc(ast.get_docstring(node) or ""),
            })
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if isinstance(getattr(node, "parent", None), ast.Module):
            if len(self.summary["functions"]) < MAX_ITEMS:
                self.summary["functions"].append({
                    "name": node.name,
                    "description": _clean_doc(ast.get_docstring(node) or ""),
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
            return
        self._deps.add(name)
        self.summary["dependencies"].append(name)


def _collect_py_files(root_path: Path):
    """Sorted .py files; ignore dirs match relative parts only, so a root
    that itself lives under e.g. ``tests/`` still maps fully."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames
            if d not in IGNORE_DIRS
            and not os.path.islink(os.path.join(dirpath, d)))
        for name in sorted(filenames):
            if name.endswith(".py"):
                found.append(Path(dirpath) / name)
    return found


def analyze_project(root_path: Path) -> Dict[str, Any]:
    root_path = Path(root_path)
    project_map: Dict[str, Any] = {
        "project_name": "Graphiti Fractal (Mark)",
        "version": "2.0.0",
        "structure": [],
        "skipped_files": 0,
    }
    py_files = _collect_py_files(root_path)
    if len(py_files) > MAX_FILES:
        project_map["skipped_files"] += len(py_files) - MAX_FILES
        py_files = py_files[:MAX_FILES]

    for file_path in py_files:
        try:
            if file_path.is_symlink() or file_path.stat().st_size > MAX_FILE_BYTES:
                project_map["skipped_files"] += 1
                continue
            tree = ast.parse(file_path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                for child in ast.iter_child_nodes(node):
                    child.parent = node
            analyzer = ProjectAnalyzer(file_path, root_path)
            analyzer.visit(tree)
            project_map["structure"].append(analyzer.summary)
        except Exception as e:  # one bad module must not lose the whole map
            project_map["skipped_files"] += 1
            logger.error("Error analyzing %s: %s", file_path, type(e).__name__)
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
    result = analyze_project(args.root)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    logger.info("Analysis complete: %d modules, %d skipped -> %s",
                len(result["structure"]), result["skipped_files"], output_file)


if __name__ == "__main__":
    main()
