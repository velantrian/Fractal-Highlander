"""Build or verify a hash manifest for an offline, separately taken backup.

Runnable both as documented (``python -m scripts.backup_manifest``) and
directly (``python scripts/backup_manifest.py``) from any directory.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.backup_manifest import verify_manifest, write_manifest  # noqa: E402


def _inert(message: str, *, max_len: int = 500) -> str:
    """One bounded line: backup paths must not forge extra report lines."""
    cleaned = " ".join(
        "".join(ch if ch.isprintable() else " " for ch in message).split())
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
        print(f"❌ {type(exc).__name__}: {_inert(str(exc))}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
