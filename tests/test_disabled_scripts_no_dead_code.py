"""Disabled legacy scripts carry no reactivatable body (2026-12-15).

The seven legacy mutators used to keep their full bodies below a
``raise SystemExit``: deleting one line reactivated whole-graph raw
deletes, a fallback default password, cross-scope SAME_AS merging, and a
hardcoded owner identity. The bodies are now removed; these guards keep
them removed. The L2/L3 manual entry points likewise take an explicit
entity name instead of reading a stale hardcoded person's context.
"""
import ast
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
DISABLED = (
    "backfill_authored_edges.py",
    "cleanup_bad_nodes.py",
    "cleanup_test_data.py",
    "ingest_manifest.py",
    "migration_link_entities.py",
    "migration_normalize_names.py",
    "seed_identity.py",
)
BANNED = (
    "detach", "graphdatabase", "please_change_me", "sergey", "сергей",
    "execute_query", "merge (", "load_dotenv", "session.run",
    "add_episode", "ingest_pipeline",
)


def test_disabled_scripts_have_no_executable_body():
    for name in DISABLED:
        src = (SCRIPTS / name).read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert len(tree.body) == 1, name
        assert isinstance(tree.body[0], ast.Raise), name
        lowered = src.lower()
        for token in BANNED:
            assert token not in lowered, (name, token)


def test_all_disabled_scripts_exit_nonzero_with_reason():
    for name in DISABLED:
        proc = subprocess.run([sys.executable, str(SCRIPTS / name)],
                              capture_output=True, text=True, timeout=30)
        assert proc.returncode != 0, name
        assert "disabled" in (proc.stderr + proc.stdout).lower(), name


def test_layer_manual_entry_points_require_explicit_entity():
    for rel, func in (("layers/l2_semantic.py", "test_l2"),
                      ("layers/l3_fractal.py", "test_l3")):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "Sergey" not in src and "Сергей" not in src, rel
        tree = ast.parse(src)
        fn = next(n for n in tree.body
                  if isinstance(n, ast.AsyncFunctionDef) and n.name == func)
        # entity_name is a required positional, never a default person
        assert [a.arg for a in fn.args.args] == ["entity_name"], rel
        assert fn.args.defaults == [], rel
        assert "usage:" in src and "sys.argv" in src, rel
