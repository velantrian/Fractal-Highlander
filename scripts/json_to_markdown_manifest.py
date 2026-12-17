"""Render project_structure.json as a Markdown manifest.

The JSON is untrusted input (docstrings/paths from the tree): every field
is rendered as one inert line so stored text cannot forge headings, links,
images or raw HTML, invisible glyphs cannot mint twin module paths or
attest phantom entries, the input and item counts are bounded with any
truncation said aloud in the manifest, malformed shapes (including
duplicate JSON keys) fail with a clear ValueError before anything is
written, and a symlinked output — or an output that is the input file
itself, hardlink included — is refused so the source map is never
destroyed by its own rendering. A module path repeated verbatim (or
rendering to the same path once invisible glyphs are stripped) is
refused: one file attested twice inflates the map. Distinct spellings
that merely look alike (Cyrillic/Greek homoglyphs, l/I/1, O/0, case,
fullwidth) are NOT merged or refused — two such files/classes can
honestly coexist — but the manifest flags each twin pair aloud for
review, and a dependency whose head only look-alike-matches an internal
root is flagged instead of silently dropped from the internal links.
"""
import argparse
import math
import re
import json
import os
import sys
import unicodedata
from pathlib import Path

# Mirror of core.text_utils.safe_type_name: standalone script (no core
# import), pinned by tests/test_outer_type_name_log_forging_hardening.py.
_SAFE_TYPE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,127}")


def _real_isinstance(value, types) -> bool:
    """isinstance by real type: a hostile __class__ property must not
    run (it leaked its secret / forged BaseException through every
    isinstance below, probe 2026-12-17), and a spoofed __class__
    attests nothing. Honest subclasses still pass."""
    return issubclass(type(value), types)


def safe_type_name(value) -> str:
    try:
        name = value.__name__ if _real_isinstance(value, type) else type(value).__name__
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

MAX_INPUT_BYTES = 16 << 20
MAX_MODULES = 5000
MAX_ITEMS = 500
MAX_FIELD_CHARS = 2000
_INTERNAL = ("core", "layers", "knowledge", "queries", "experience", "api")

# Glyphs that render as blank space but are not whitespace: a path carrying
# one ("core/memory" + U+2800 + ".py") mints a twin module beside the honest
# one, and an invisible-only field attests a phantom entry.
_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
# Markdown/HTML metacharacters escaped in prose fields so stored text stays
# inert text, never a clickable link, tracking image or raw HTML tag.
_MD_ESCAPE = frozenset("\\`*_[]<>|~")


# Mirror of core.text_utils.MC_VIRAMA_GLYPHS (16): this module is
# standalone (no core import), so the set is copied in full and
# pinned by tests/test_mc_virama_outer_layers_hardening.py.
_MC_VIRAMAS = frozenset(
    "\ua953\ua9c0\u1b44\U000111c0\U00011235\U0001134d\U000116b6\U0001193d"
    "\U0001d165\U0001d16d\u1715\u1734\u1baa\u1bf2\u1bf3\U00011f41"
)


def _is_invisible(ch: str) -> bool:
    return (
        ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS or ch in _FORMAT_MN
        or unicodedata.category(ch) in ("Cc", "Cf", "Co", "Cn", "Me")
        or "\ufe00" <= ch <= "\ufe0f"          # variation selectors
        or "\U000e0100" <= ch <= "\U000e01ef"  # variation selectors supplement
    )


def _has_visible(text: str) -> bool:
    return any(not _is_invisible(ch)
               and unicodedata.category(ch)[0] in "LNSP" for ch in text)


def _inert(value, *, limit=MAX_FIELD_CHARS, prose=True) -> str:
    if not _real_isinstance(value, str):
        raise ValueError(f"expected text field, got {safe_type_name(value)}")
    if type(value) is not str:
        # Read the stored characters through the base class: a str
        # subclass overriding __iter__ forges or leaks (probe
        # 2026-12-17, same rule as safe_stderr_print above).
        value = str.__getitem__(value, slice(None))
    kept = [ch for ch in value if not _is_invisible(ch) and ch != "`"]
    text = " ".join("".join(kept).split())
    if not _has_visible(text):
        return ""
    if prose:
        text = "".join("\\" + ch if ch in _MD_ESCAPE else ch for ch in text)
    if len(text) > limit:  # truncation is marked, never silent
        text = text[: max(limit - 1, 0)] + "…"
    return text


def _required(value, field, *, limit) -> str:
    """Identifier field (module path, class/function name): visible or refusal."""
    text = _inert(value, limit=limit, prose=False)
    # Identity base is letters/numbers/other-symbols: a bare "$"/"+"
    # (Sc/Sm) or "..." attested a phantom module nobody can read back;
    # prose fields keep them as visible text.
    if not text or not any(unicodedata.category(ch)[0] in "LN"
                           or unicodedata.category(ch) == "So"
                           for ch in text):
        raise ValueError(f"{field} must contain visible text")
    return text


def _items(value, field):
    """(shown items, total count) — the caller says truncation aloud."""
    if not _real_isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    if type(value) is not list:
        # Stored items through the base class: a list subclass
        # overriding __getitem__/__len__ forges or leaks.
        value = list.__getitem__(value, slice(None))
    return value[:MAX_ITEMS], len(value)


def _truncation_note(field, shown, total) -> str:
    return f"> ⚠️ Усечено ({field}): показано {shown} из {total}."


# Visual-twin skeleton, flag-only (never a merge/refusal key): mirror of
# core.access_gate._identity_key's Cyrillic/Greek + same-script tables
# (standalone script, no core import), plus NFKC so fullwidth spellings
# flag too. Exemplar pairs are pinned against the central key by
# tests/test_manifest_twin_duplicate_hardening.py; the central rare-glyph
# registry is deliberately not copied, so exotic-script twins may pass
# unflagged here — a named residual, not a silent merge.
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
MAX_TWIN_WARNINGS = 20


def _twin_key(text: str) -> str:
    return unicodedata.normalize("NFKC", text).translate(_SKELETON_UPPER) \
        .casefold().translate(_SKELETON).translate(_SAME_SCRIPT)


def _twin_warnings(names, kind, warnings) -> None:
    """Flag distinct spellings of one visual identity, in encounter order.

    Exact repeats are the caller's business (module paths refuse them;
    class/function redefinition is honest Python and stays unflagged).
    """
    seen = {}
    for name in names:
        key = _twin_key(name)
        first = seen.setdefault(key, name)
        if first != name:
            warnings.append(
                f"> ⚠️ Визуальные двойники ({kind}): `{first}` и `{name}` "
                "выглядят одинаково — проверьте, что это разные сущности.")


def _emit_twin_warnings(md, warnings) -> None:
    md.extend(warnings[:MAX_TWIN_WARNINGS])
    if len(warnings) > MAX_TWIN_WARNINGS:
        md.append(_truncation_note(
            "twin warnings", MAX_TWIN_WARNINGS, len(warnings)))


def _no_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _strict_float(literal):
    # Mirror of core.text_utils.strict_json_float: standalone script.
    # 1e999 -> inf / 1e-999 -> 0.0 would silently re-mean a number
    # the manifest then renders as fact (probe 2026-12-17).
    value = float(literal)
    if not math.isfinite(value):
        raise ValueError(f"JSON float out of range: {literal[:64]!r}")
    if value == 0.0 and any(ch in "123456789"
                            for ch in literal.split("e")[0].split("E")[0]):
        raise ValueError(f"JSON float underflows to zero: {literal[:64]!r}")
    return value


def convert_json_to_markdown(json_path: Path, output_path: Path):
    json_path, output_path = Path(json_path), Path(output_path)
    if output_path.is_symlink():
        raise ValueError("refusing to write through a symlinked output path")
    if json_path.resolve() == output_path.resolve() or (
        output_path.exists() and os.path.samefile(json_path, output_path)
    ):
        raise ValueError("refusing to overwrite the input project map")
    if json_path.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError("project map JSON is too large")
    try:
        data = json.loads(
            json_path.read_text(encoding="utf-8"),
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=lambda name: (_ for _ in ()).throw(
                ValueError(f"non-JSON constant: {name}")),
            parse_float=_strict_float,
        )
    except RecursionError:
        raise ValueError("project map JSON is nested too deeply") from None
    if not _real_isinstance(data, dict):
        raise ValueError("project map must be a JSON object")
    structure = data.get("structure")
    if not _real_isinstance(structure, list):
        raise ValueError("project map structure must be a list")

    md = [f"# Архитектурный Манифест: {_inert(data.get('project_name', ''), limit=200)}",
          f"Версия системы: {_inert(data.get('version', ''), limit=100)}",
          "\nЭтот документ описывает внутреннюю структуру и взаимосвязи модулей системы Марк.",
          "\n## Основные компоненты и зависимости\n"]
    if len(structure) > MAX_MODULES:
        md.append(_truncation_note("structure", MAX_MODULES, len(structure)))

    # Module paths first: an exact rendered repeat (including one minted
    # by stripping invisible glyphs) attests one file twice — refuse
    # before writing. Look-alike-distinct paths only flag (see docstring).
    module_paths = []
    for item in structure[:MAX_MODULES]:
        if not _real_isinstance(item, dict):
            raise ValueError("structure entries must be objects")
        module_paths.append(
            _required(item.get("path", ""), "path", limit=500))
    if len(set(module_paths)) != len(module_paths):
        raise ValueError("duplicate module path in project map")
    module_warnings = []
    _twin_warnings(module_paths, "модули", module_warnings)
    _emit_twin_warnings(md, module_warnings)

    for item, module_path in zip(structure[:MAX_MODULES], module_paths):
        warnings = []
        md.append(f"### 📄 Модуль: `{module_path}`")
        description = _inert(item.get("description", ""))
        if description:
            md.append(f"**Описание**: {description}")
        classes, classes_total = _items(item.get("classes", []), "classes")
        class_names = []
        if classes:
            md.append("- **Классы**:")
            for cls in classes:
                if not _real_isinstance(cls, dict):
                    raise ValueError("class entries must be objects")
                methods_raw, methods_total = _items(cls.get("methods", []), "methods")
                methods = [_inert(m, limit=200) for m in methods_raw]
                methods = [m for m in methods if m]
                methods_str = f" (Методы: {', '.join(methods)})" if methods else ""
                if methods_total > MAX_ITEMS:
                    methods_str += f" [усечено: {MAX_ITEMS} из {methods_total}]"
                desc = _inert(cls.get("description", ""))
                class_name = _required(
                    cls.get("name", ""), "class name", limit=200)
                class_names.append(class_name)
                md.append(f"  * `{class_name}`"
                          f"{methods_str}{' — ' + desc if desc else ''}")
            if classes_total > MAX_ITEMS:
                md.append("  " + _truncation_note("classes", MAX_ITEMS, classes_total))
        _twin_warnings(class_names, "классы", warnings)
        functions, functions_total = _items(item.get("functions", []), "functions")
        function_names = []
        if functions:
            md.append("- **Функции**:")
            for fn in functions:
                if not _real_isinstance(fn, dict):
                    raise ValueError("function entries must be objects")
                desc = _inert(fn.get("description", ""))
                function_name = _required(
                    fn.get("name", ""), "function name", limit=200)
                function_names.append(function_name)
                md.append(f"  * `{function_name}`"
                          f"{' — ' + desc if desc else ''}")
            if functions_total > MAX_ITEMS:
                md.append("  " + _truncation_note("functions", MAX_ITEMS, functions_total))
        _twin_warnings(function_names, "функции", warnings)
        deps_raw, deps_total = _items(item.get("dependencies", []), "dependencies")
        deps = [_inert(d, limit=300) for d in deps_raw]
        internal = []
        internal_keys = {_twin_key(root) for root in _INTERNAL}
        for dep in deps:
            head = dep.split(".")[0]
            if head in _INTERNAL:
                if dep not in internal:  # one link attested once
                    internal.append(dep)
            elif dep and _twin_key(head) in internal_keys:
                # Look-alike internal root: not an internal link (that
                # would attest a false edge), but never silently dropped.
                warnings.append(
                    f"> ⚠️ Зависимость-двойник внутренней: `{dep}` "
                    "не засчитана как внутренняя связь — проверьте написание.")
        if internal:
            md.append(f"- **Связи**: {', '.join(internal)}")
        if deps_total > MAX_ITEMS:
            md.append(_truncation_note("dependencies", MAX_ITEMS, deps_total))
        _emit_twin_warnings(md, warnings)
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
