"""Paragraph-separator spellings and word-boundary hard splits.

Probed 2026-12-16: both splitters recognised only the literal "\\n\\n".
A Windows document ("\\r\\n\\r\\n"), a blank line carrying spaces/tabs, a
classic-Mac "\\r\\r", U+2028/U+2029, NEL or a form feed was one giant
paragraph, so semantic chunks merged across the real paragraph boundary
(long CRLF text chunked [1499, 1499, 1403] where the LF spelling gave
paragraph-respecting [1499, 499, 1499, 899]) and kept raw "\\r" inside
ingested chunks.  Separately, a long sentence with no ".!?" (a list, a
log, code) was hard-split at exactly max_chunk_size, cutting words in
half even when every word was far shorter than the limit.
"""
import random

import pytest

from core.text_utils import (
    split_into_paragraphs,
    split_into_semantic_chunks,
)

SEPARATORS = [
    "\n\n",
    "\r\n\r\n",
    "\r\r",
    "\n \n",
    "\n\t\n",
    "\n\u00a0\n",
    "\r\n\n",
    "\n\r\n",
    "\n\n\n",
    "\u2028\u2028",
    "\u2029",
    "\x85\x85",
    "\x0b\x0b",
    "\x0c",
]


@pytest.mark.parametrize("sep", SEPARATORS)
def test_paragraph_separator_spellings(sep):
    text = f"Alpha paragraph one.{sep}Beta paragraph two."
    assert split_into_paragraphs(text) == [
        "Alpha paragraph one.",
        "Beta paragraph two.",
    ]


@pytest.mark.parametrize("sep", SEPARATORS)
def test_semantic_chunks_respect_separator_spellings(sep):
    text = f"Alpha paragraph one.{sep}Beta paragraph two."
    chunks = split_into_semantic_chunks(
        text, max_chunk_size=25, min_chunk_size=0)
    assert chunks == ["Alpha paragraph one.", "Beta paragraph two."]


def test_single_line_break_is_not_a_paragraph():
    for sep in ("\n", "\r\n", "\r", "\u2028", "\x85"):
        text = f"line one{sep}line two"
        parts = split_into_paragraphs(text)
        assert len(parts) == 1
        assert "line one" in parts[0] and "line two" in parts[0]


def test_long_crlf_document_chunks_like_lf_document():
    lf = ("word " * 400) + "\n\n" + ("other " * 400)
    crlf = ("word " * 400) + "\r\n\r\n" + ("other " * 400)
    lf_chunks = split_into_semantic_chunks(lf, 1500, 200)
    crlf_chunks = split_into_semantic_chunks(crlf, 1500, 200)
    assert [len(c) for c in crlf_chunks] == [len(c) for c in lf_chunks]
    assert all("\r" not in c for c in crlf_chunks)
    # No chunk mixes the two paragraphs.
    assert all("word" not in c or "other" not in c for c in crlf_chunks)


def test_hard_split_breaks_on_word_boundary():
    words = [f"word{i:03d}" for i in range(200)]
    text = " ".join(words)  # one long "sentence", no .!?
    chunks = split_into_semantic_chunks(text, 100, 0)
    assert all(len(c) <= 100 for c in chunks)
    assert " ".join(chunks).split() == words


def test_hard_split_still_cuts_a_single_overlong_token():
    text = "x" * 250
    chunks = split_into_semantic_chunks(text, 100, 0)
    assert [len(c) for c in chunks] == [100, 100, 50]
    assert "".join(chunks) == text


def test_hard_split_short_word_before_overlong_token():
    text = "short " + "x" * 250
    chunks = split_into_semantic_chunks(text, 100, 0)
    assert all(len(c) <= 100 for c in chunks)
    assert chunks[0] == "short"
    assert "".join(chunks[1:]) == "x" * 250


def test_chunking_preserves_words_property():
    rng = random.Random(20261216)
    for _ in range(500):
        words = [
            "".join(rng.choice("abcXYZ019")
                    for _ in range(rng.randint(1, 12)))
            for _ in range(rng.randint(1, 60))
        ]
        sep = rng.choice(
            [" ", ". ", "\n", "\n\n", "\r\n\r\n", "! ", "? ", "\n \n"])
        text = sep.join(words)
        max_size = rng.randint(13, 80)
        min_size = rng.randint(0, max_size)
        chunks = split_into_semantic_chunks(text, max_size, min_size)
        assert all(len(c) <= max_size for c in chunks)
        got = (
            " ".join(chunks)
            .replace(".", " ").replace("!", " ").replace("?", " ")
            .split()
        )
        assert got == words
