"""FactStore text must refuse unassigned (Cn) glyphs, as channel does.

Probe 2026-12-17: channel_gateway _text was closed against Cn the
same night, but fact_store _fact_text still accepted every one of
the 825,279 Cn codepoints mid-fact (full-Unicode scan) -- stored
raw, handed to the agent verbatim, invisible to the reader: a
hidden-payload carrier inside durable memory. Visible U+FFFD and
U+1680 stay legal free text, same judgement as the channel surface.
"""
import pytest

from core.fact_store import FactStore

CN = ["\u2065", "\ufff0", "\ud7ff", "\u0378", "\u0530", "\u0558",
      "\u31ef", "\U000e0002", "\U0010ffff"]


@pytest.mark.parametrize("glyph", CN)
def test_cn_mid_fact_refused_on_write(glyph):
    store = FactStore(":memory:")
    with pytest.raises(ValueError, match="invisible payload"):
        store.write_fact("velan", f"alpha{glyph}beta", fact_id="F1")
    assert store.records("velan") == []
    store.close()


@pytest.mark.parametrize("glyph", CN)
def test_cn_tampered_row_refused_on_read(glyph):
    store = FactStore(":memory:")
    store._conn.execute(
        "INSERT INTO facts VALUES (?,?,?,?,?)",
        ("F1", "velan", f"alpha{glyph}beta", "[]", "[]"))
    store._conn.commit()
    with pytest.raises(ValueError, match="invisible payload"):
        store.records("velan")
    store.close()


@pytest.mark.parametrize("text", [
    "обычный факт о Велане",
    "café résumé",
    "family 👨‍👩‍👧 fact",
    "visible replacement � stays",
    "ogham space in free text",
    "tab\tand\nnewline",
])
def test_honest_text_still_stored(text):
    store = FactStore(":memory:")
    store.write_fact("velan", text, fact_id="F1")
    assert store.records("velan")[0].source.text == text
    store.close()
