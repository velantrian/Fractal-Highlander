"""Float underflow/overflow must not flip a tombstone marker.

Probe 2026-12-17: ``{"content": "...", "deleted": 1e-999}`` imported
as live memory -- json.loads underflowed the nonzero literal to 0.0,
so the tombstone marker read as not-set and deleted material
resurrected. ``1e999`` likewise overflowed to inf past
parse_constant. The import parser now refuses float literals that
cannot keep their zero/non-zero or finite meaning; honest 0.0,
0e999, subnormals and ordinary floats stay legal.
"""
import pytest

from core.memory_import import build_import_plan


def _plan(tmp_path, text, suffix=".json"):
    path = tmp_path / f"import{suffix}"
    path.write_text(text, encoding="utf-8")
    return build_import_plan(str(path))


@pytest.mark.parametrize("literal", ["1e-999", "-1e-999", "1E-999",
                                     "0.1e-998", "5e-3240"])
def test_underflow_deleted_marker_refused(tmp_path, literal):
    with pytest.raises(ValueError):
        _plan(tmp_path, '{"content": "secret", "deleted": %s}' % literal)


@pytest.mark.parametrize("key", ["deleted", "deleted_at", "tombstone",
                                 "erased", "removed_at"])
def test_underflow_any_tombstone_key_refused(tmp_path, key):
    with pytest.raises(ValueError):
        _plan(tmp_path, '{"content": "secret", "%s": 1e-999}' % key)


def test_underflow_nested_and_jsonl_refused(tmp_path):
    with pytest.raises(ValueError):
        _plan(tmp_path,
              '{"items": [{"content": "secret", "deleted": 1e-999}]}')
    with pytest.raises(ValueError):
        _plan(tmp_path, '{"content": "secret", "deleted": 1e-999}\n',
              suffix=".jsonl")


@pytest.mark.parametrize("literal", ["1e999", "-1e999", "1.5e400"])
def test_overflow_float_refused(tmp_path, literal):
    with pytest.raises(ValueError):
        _plan(tmp_path, '{"content": "x", "score": %s}' % literal)


@pytest.mark.parametrize("literal,skipped", [
    ("0", 0), ("0.0", 0), ("-0.0", 0), ("0e999", 0), ("0.00e-999", 0),
    ("1", 1), ("1e-300", 1), ("5e-324", 1), ("0.5", 1),
])
def test_honest_marker_values_unchanged(tmp_path, literal, skipped):
    plan = _plan(tmp_path, '{"content": "note", "deleted": %s}' % literal)
    assert plan["skipped_deleted"] == skipped
    assert plan["entry_count"] == 1 - skipped


def test_ordinary_floats_still_import(tmp_path):
    plan = _plan(tmp_path,
                 '{"content": "note", "confidence": 0.25, "ratio": 1e-10}')
    assert plan["entry_count"] == 1
    assert plan["skipped_deleted"] == 0
