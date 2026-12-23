"""Egyptian blank / format-Mn twins in external memory import.

Egyptian full/half blank (U+13441/U+13442, Lo) and the musical null
notehead (U+1D159, So) were missing from the local blank set, so
"fact<blank>" minted a visually identical twin entry beside "fact"
and a blank-only string previewed as real memory. Invisible Mn
modifiers (Mongolian FVS, Egyptian mirror/damaged, Khitan filler)
were kept by cleaning the same way. The lost sign U+13443 and the
real notehead U+1D158 are visible and stay legal.
"""

import hashlib
import json

import pytest

from core.memory_import import apply_import_plan, build_import_plan
from tests.support.egyptian import LOST_SIGN

BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
FORMAT_MN = (
    ["\u180b", "\u180c", "\u180d", "\u180f", "\U00013440", "\U00016fe4"]
    + [chr(cp) for cp in range(0x13447, 0x13456)]
)
INVISIBLE = BLANKS + FORMAT_MN


def _write(tmp_path, name, payload):
    path = tmp_path / name
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("glyph", INVISIBLE)
def test_invisible_twin_folds_into_honest_entry(tmp_path, glyph):
    plan = build_import_plan(
        _write(tmp_path, "a.json", ["fact", "fact" + glyph, glyph + "fact"])
    )
    assert plan["entry_count"] == 1
    assert plan["_payload"] == ["fact"]


@pytest.mark.parametrize("glyph", INVISIBLE)
def test_invisible_only_entry_not_attested(tmp_path, glyph):
    plan = build_import_plan(_write(tmp_path, "a.json", [glyph, "real"]))
    assert plan["_payload"] == ["real"]


@pytest.mark.parametrize("glyph", BLANKS)
def test_blank_content_does_not_hide_sibling_text(tmp_path, glyph):
    plan = build_import_plan(
        _write(tmp_path, "a.json", {"content": glyph, "note": "real memory"})
    )
    assert plan["_payload"] == ["real memory"]


def test_visible_neighbours_stay_legal(tmp_path):
    entries = [f"lost {LOST_SIGN} sign", "note \U0001d158 head", "café", "Велан"]
    plan = build_import_plan(_write(tmp_path, "a.json", entries))
    assert plan["_payload"] == entries


@pytest.mark.parametrize("glyph", INVISIBLE)
def test_forged_payload_with_invisible_twin_refused(glyph):
    text = "fact" + glyph
    plan = {
        "mode": "PREVIEW",
        "source_path": "x.json",
        "source_type": "json",
        "source_sha256": "0" * 64,
        "origin_class": "untrusted",
        "target_group_id": "imports",
        "entry_count": 1,
        "entries": [{
            "index": 1,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "chars": len(text),
            "preview": text[:240],
        }],
        "_payload": [text],
        "writes_performed": False,
    }
    import asyncio

    with pytest.raises(ValueError):
        asyncio.run(apply_import_plan(object(), plan, apply=True))
