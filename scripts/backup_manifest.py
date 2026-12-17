"""Build or verify a hash manifest for an offline, separately taken backup.

Runnable both as documented (``python -m scripts.backup_manifest``) and
directly (``python scripts/backup_manifest.py``) from any directory.
"""
import argparse
import json
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.backup_manifest import verify_manifest, write_manifest  # noqa: E402


_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
from core.text_utils import MC_VIRAMA_GLYPHS, safe_type_name

_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils

def _inert(message: str, *, max_len: int = 500) -> str:
    """One bounded line: backup paths must not forge extra report lines."""
    # Mc viramas / blank glyphs / Me / variation selectors are
    # printable yet render as nothing: "path"+U+A9C0 forged a twin
    # backup path in the error line beside the honest spelling.
    cleaned = " ".join(
        "".join(ch if ch.isprintable() and ch not in _MC_VIRAMAS
                and ch not in _BLANK_GLYPHS and ch not in _FORMAT_MN
                and unicodedata.category(ch) not in ("Me", "Co", "Cn")
                and not "\ufe00" <= ch <= "\ufe0f"
                and not "\U000e0100" <= ch <= "\U000e01ef"
                else " " for ch in message).split())
    return cleaned[:max_len] + ("…" if len(cleaned) > max_len else "")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify bytes of an offline Neo4j backup set",
        allow_abbrev=False)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--create", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.create:
            print(write_manifest(args.directory))
        else:
            print(json.dumps(verify_manifest(args.directory),
                             ensure_ascii=False))
    except (ValueError, OSError) as exc:
        # Operator error / tampered backup: one honest line, exit 1,
        # never a raw traceback (mismatch lists can name 200k files).
        print(f"❌ {safe_type_name(exc)}: {_inert(str(exc))}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
