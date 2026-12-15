"""Render project_structure.json as a Markdown manifest.

The JSON is untrusted input (docstrings/paths from the tree): every field
is rendered as one inert line so stored text cannot forge headings, the
input and item counts are bounded, malformed shapes fail with a clear
ValueError before anything is written, and a symlinked output is refused.
"""
import argparse
import json
import unicodedata
from pathlib import Path

MAX_INPUT_BYTES = 16 << 20
MAX_MODULES = 5000
MAX_ITEMS = 500
MAX_FIELD_CHARS = 2000
_INTERNAL = ("core", "layers", "knowledge", "queries", "experience", "api")


def _inert(value, *, limit=MAX_FIELD_CHARS) -> str:
    if not isinstance(value, str):
        raise ValueError(f"expected text field, got {type(value).__name__}")
    kept = [ch for ch in value
            if unicodedata.category(ch) not in ("Cc", "Cf") and ch != "`"]
    return " ".join("".join(kept).split())[:limit]


def _items(value, field):
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    return value[:MAX_ITEMS]


def convert_json_to_markdown(json_path: Path, output_path: Path):
    json_path, output_path = Path(json_path), Path(output_path)
    if output_path.is_symlink():
        raise ValueError("refusing to write through a symlinked output path")
    if json_path.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError("project map JSON is too large")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("project map must be a JSON object")
    structure = data.get("structure")
    if not isinstance(structure, list):
        raise ValueError("project map structure must be a list")

    md = [f"# Архитектурный Манифест: {_inert(data.get('project_name', ''), limit=200)}",
          f"Версия системы: {_inert(data.get('version', ''), limit=100)}",
          "\nЭтот документ описывает внутреннюю структуру и взаимосвязи модулей системы Марк.",
          "\n## Основные компоненты и зависимости\n"]

    for item in structure[:MAX_MODULES]:
        if not isinstance(item, dict):
            raise ValueError("structure entries must be objects")
        md.append(f"### 📄 Модуль: `{_inert(item.get('path', ''), limit=500)}`")
        description = _inert(item.get("description", ""))
        if description:
            md.append(f"**Описание**: {description}")
        classes = _items(item.get("classes", []), "classes")
        if classes:
            md.append("- **Классы**:")
            for cls in classes:
                if not isinstance(cls, dict):
                    raise ValueError("class entries must be objects")
                methods = [_inert(m, limit=200)
                           for m in _items(cls.get("methods", []), "methods")]
                methods_str = f" (Методы: {', '.join(methods)})" if methods else ""
                desc = _inert(cls.get("description", ""))
                md.append(f"  * `{_inert(cls.get('name', ''), limit=200)}`"
                          f"{methods_str}{' — ' + desc if desc else ''}")
        functions = _items(item.get("functions", []), "functions")
        if functions:
            md.append("- **Функции**:")
            for fn in functions:
                if not isinstance(fn, dict):
                    raise ValueError("function entries must be objects")
                desc = _inert(fn.get("description", ""))
                md.append(f"  * `{_inert(fn.get('name', ''), limit=200)}`"
                          f"{' — ' + desc if desc else ''}")
        deps = [_inert(d, limit=300)
                for d in _items(item.get("dependencies", []), "dependencies")]
        internal = [d for d in deps if d.split(".")[0] in _INTERNAL]
        if internal:
            md.append(f"- **Связи**: {', '.join(internal)}")
        md.append("\n---")

    # Build fully before writing: a malformed map never leaves a partial file.
    output_path.write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the project map as Markdown", allow_abbrev=False)
    parser.add_argument("--input", type=Path,
                        default=Path.cwd() / "project_structure.json")
    parser.add_argument("--output", type=Path,
                        default=Path.cwd() / "architecture_manifest.md")
    args = parser.parse_args()
    convert_json_to_markdown(args.input, args.output)
    print(f"✅ Манифест успешно создан: {args.output}")


if __name__ == "__main__":
    main()
