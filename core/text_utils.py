"""
Text Utilities Module

Consolidated text processing functions used across the application.
Eliminates duplication of fingerprint, normalize_text, etc.
"""

import hashlib
import re
import unicodedata
from typing import List


def _plain_str(value: str) -> str:
    # A str subclass can override __iter__/__str__ and forge content:
    # fingerprint(Evil("zzz")) hashed "abc". Rebuild a plain str from the
    # real stored characters, bypassing every override.
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


def _require_str(value, field: str = "text") -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    return _plain_str(value)


def _require_int(value, field: str) -> int:
    # bool is an int subclass: True as a length silently meant 1.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an integer")
    return value


def _safe_unicode(text: str) -> str:
    """Lone surrogates cannot be UTF-8 encoded; one bad char must not crash
    fingerprinting of the whole episode. Replace, do not drop silently."""
    # C-speed scan first: the per-char Python loop cost ~2.5s per 10M
    # chars even when no surrogate was present.
    if not _SURROGATE_RE.search(text):
        return text
    return _SURROGATE_RE.sub("\ufffd", text)


_SURROGATE_RE = re.compile("[\ud800-\udfff]")
# Every Unicode Cf (format) codepoint, verified exhaustively against
# unicodedata.category for this Python's Unicode version.
_FORMAT_RE = re.compile(
    "[\u00ad\u0600-\u0605\u061c\u06dd\u070f\u0890\u0891\u08e2"
    "\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f"
    "\ufeff\ufff9-\ufffb\U000110bd\U000110cd\U00013430-\U0001343f"
    "\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0001"
    "\U000e0020-\U000e007f]"
)


# Scripts whose letters contain Latin/Cyrillic look-alikes. Mixing any two
# of these in one identifier can mint a visually identical twin partition
# (Greek omicron for o, Cherokee for Latin capitals, Armenian for a...).
# Pure identifiers in any one script stay valid; scripts without Latin
# look-alikes (Han, kana, Hangul, Hebrew, Arabic) are not restricted.
_CONFUSABLE_SCRIPTS = (
    ("latin", ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F),
               (0x1E00, 0x1EFF))),
    ("cyrillic", ((0x0400, 0x04FF), (0x0500, 0x052F), (0x1C80, 0x1C8F),
                  (0xA640, 0xA69F))),
    ("greek", ((0x0370, 0x03FF), (0x1F00, 0x1FFF))),
    ("armenian", ((0x0530, 0x058F),)),
    ("georgian", ((0x10A0, 0x10FF), (0x1C90, 0x1CBF), (0x2D00, 0x2D2F))),
    ("cherokee", ((0x13A0, 0x13FF), (0xAB70, 0xABBF))),
)


def is_mixed_script_identifier(text: str) -> bool:
    """True when confusable scripts mix in one identifier.

    A look-alike such as Cyrillic \u0430 or Greek \u03bf in "admin" mints a
    parallel partition that renders identically to the real one. NFKC runs
    first so fullwidth/math-bold letters fold to the Latin they imitate
    instead of slipping past as a separate script. Pure Cyrillic, pure
    Greek and pure Latin identifiers are fine; only the mix is refused,
    and only for identifier fields, never for free human-readable labels.
    A combining mark left over after NFKC composition (decomposed \u0439
    composes away) is also a twin-maker and counts as mixed.
    """
    if not isinstance(text, str):
        return True
    plain = _safe_unicode(_plain_str(text))
    # Compatibility forms (fullwidth, math-bold, circled) fold to plain
    # letters elsewhere in the system, so storing them raw mints a twin
    # of the folded identifier even when the folded form is single-script.
    for ch in plain:
        if unicodedata.decomposition(ch).startswith("<") and any(
                c.isalnum()
                for c in unicodedata.normalize("NFKC", ch)):
            return True
    folded = unicodedata.normalize("NFKC", plain)
    scripts = set()
    for ch in folded:
        if unicodedata.category(ch) in ("Mn", "Me"):
            return True
        o = ord(ch)
        for name, ranges in _CONFUSABLE_SCRIPTS:
            if any(lo <= o <= hi for lo, hi in ranges):
                scripts.add(name)
                break
        if len(scripts) > 1:
            return True
    return False


def _strip_format(text: str) -> str:
    return _FORMAT_RE.sub("", text)


def normalize_text(text: str) -> str:
    """
    Normalize text for fingerprinting and comparison.
    
    - Strips whitespace
    - Collapses multiple spaces
    - Converts to lowercase
    
    Args:
        text: Input text
        
    Returns:
        Normalized text string
    """
    # NFKC folds compatibility forms (fullwidth Ｖ -> V); dropping format
    # characters (zero-width space/joiner, BOM, soft hyphen) stops invisible
    # variants of the same memory from fingerprinting as different episodes.
    # ё->е matches normalize_entity_name: Russian writers use them freely.
    cleaned = unicodedata.normalize("NFKC", _safe_unicode(_require_str(text)))
    cleaned = _strip_format(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned.strip())
    return cleaned.casefold().replace("ё", "е")


def fingerprint(text: str) -> str:
    """
    Generate SHA256 fingerprint of normalized text.
    
    Used for deduplication of episodes and documents.
    
    Args:
        text: Input text
        
    Returns:
        SHA256 hex digest
    """
    norm = normalize_text(text)
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def legacy_fingerprint(text: str) -> str:
    """Pre-2026-12-15 fingerprint (whitespace+lowercase only).

    Stored proof keys / episode fingerprints from before the ё/NFKC/format-char
    normalization must still resolve; settlement accepts either digest.
    Texts without those features hash identically under both schemes.
    """
    norm = re.sub(r"\s+", " ", _safe_unicode(_require_str(text)).strip()).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def is_hash_like(value: str) -> bool:
    """
    Check if a string looks like a UUID or hash.
    
    Used to filter out non-human-readable identifiers from display.
    
    Args:
        value: String to check
        
    Returns:
        True if string appears to be a hash/UUID
    """
    # None/empty keep the historical "not human-readable" answer, but a
    # falsy non-string (0, False, []) is not a hash; checking truthiness
    # before type attested all of them as hash-like.
    if value is None or value == "":
        return True
    if not isinstance(value, str):
        return False
    value = _plain_str(value)
    # A hash/UUID is bounded; "--------" is punctuation, not a hash.
    if len(value) > 256:
        return False
    return bool(re.fullmatch(
        r"[0-9a-fA-F]{8,}|[0-9a-fA-F]+(?:-[0-9a-fA-F]+)+", value))


def normalize_query(query: str) -> str:
    """
    Normalize search query for fulltext search.
    
    - Lowercase
    - Remove special characters except alphanumeric and spaces
    - Collapse whitespace
    
    Args:
        query: Search query
        
    Returns:
        Normalized query string
    """
    q = _strip_format(unicodedata.normalize(
        "NFKC", _safe_unicode(_require_str(query, "query")))).lower().strip()
    q = re.sub(r"[^\w\sёа-яa-z0-9-]+", " ", q, flags=re.IGNORECASE)
    q = re.sub(r"\s+", " ", q).strip()
    return q


def normalize_fact(text: str) -> str:
    """
    Normalize fact text for deduplication.
    
    Args:
        text: Fact text
        
    Returns:
        Normalized fact string
    """
    t = _strip_format(unicodedata.normalize(
        "NFKC", _safe_unicode(_require_str(text)))).lower().strip()
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"[^\w\sа-яёa-z0-9]", "", t)
    # Punctuation removal can leave double/edge spaces, so the result
    # was not idempotent (Duet stress corpus, 2026-12-15).
    return re.sub(r"\s+", " ", t).strip()


def truncate_text(text: str, max_length: int = 240, suffix: str = "...") -> str:
    """
    Truncate text to maximum length with suffix.
    
    Args:
        text: Input text
        max_length: Maximum length before truncation
        suffix: Suffix to add when truncated
        
    Returns:
        Truncated text
    """
    max_length = _require_int(max_length, "max_length")
    suffix = _require_str(suffix, "suffix")
    if max_length < 0:
        raise ValueError("max_length must be >= 0")
    if len(suffix) > 64:
        # An unbounded suffix defeats the truncation it decorates.
        raise ValueError("suffix must be at most 64 characters")
    if text is None:
        return ""
    text = _safe_unicode(_require_str(text)).strip()
    if len(text) <= max_length:
        return text
    return text[:max_length].strip() + suffix


def split_into_paragraphs(
    text: str, 
    max_len: int = 1800, 
    overlap: int = 200
) -> List[str]:
    """
    Split text into paragraphs with optional overlap.
    
    Splits on double newlines first, then by max_len if needed.
    
    Args:
        text: Input text
        max_len: Maximum paragraph length
        overlap: Overlap between chunks when splitting long paragraphs
        
    Returns:
        List of paragraph strings
    """
    text = _safe_unicode(_require_str(text))
    max_len = _require_int(max_len, "max_len")
    overlap = _require_int(overlap, "overlap")
    if max_len < 1:
        raise ValueError("max_len must be >= 1")
    if not 0 <= overlap < max_len:
        # overlap >= max_len never advances start: infinite loop, OOM.
        raise ValueError("overlap must satisfy 0 <= overlap < max_len")
    # overlap one below max_len advances one char per chunk: 20k chars
    # became 19M chars of chunks. Cap the part count fail-closed instead
    # of amplifying memory; ordinary overlap ratios never approach it.
    step = max_len - overlap
    estimated_output = (len(text) // step + 1) * max_len
    if estimated_output > max(4 * len(text), 1_000_000):
        raise ValueError("split overlap would amplify the text too much")
    parts = []
    for block in text.split("\n\n"):
        blk = block.strip()
        if not blk:
            continue
        if len(blk) <= max_len:
            parts.append(blk)
            continue
        # Split long blocks with overlap
        start = 0
        while start < len(blk):
            end = min(len(blk), start + max_len)
            parts.append(blk[start:end])
            if end == len(blk):
                break
            start = max(0, end - overlap)
    return parts


def split_into_semantic_chunks(
    text: str,
    max_chunk_size: int = 1500,
    min_chunk_size: int = 100
) -> List[str]:
    """
    Split text into semantic chunks based on structure.
    
    Tries to split on:
    1. Double newlines (paragraphs)
    2. Single newlines
    3. Sentences (. ! ?)
    4. Hard split at max_chunk_size
    
    Args:
        text: Input text
        max_chunk_size: Maximum chunk size
        min_chunk_size: Minimum chunk size (avoid tiny chunks)
        
    Returns:
        List of chunk strings
    """
    text = _safe_unicode(_require_str(text))
    max_chunk_size = _require_int(max_chunk_size, "max_chunk_size")
    min_chunk_size = _require_int(min_chunk_size, "min_chunk_size")
    if max_chunk_size < 1:
        raise ValueError("max_chunk_size must be >= 1")
    if not 0 <= min_chunk_size <= max_chunk_size:
        raise ValueError("min_chunk_size must satisfy 0 <= min <= max_chunk_size")
    if len(text) <= max_chunk_size:
        return [text.strip()] if text.strip() else []
    
    chunks = []
    current_chunk = ""
    
    # First split by paragraphs
    paragraphs = text.split("\n\n")
    
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
            
        # If adding this paragraph exceeds max, save current and start new
        if len(current_chunk) + len(para) + 2 > max_chunk_size:
            if current_chunk:
                chunks.append(current_chunk.strip())
            
            # If paragraph itself is too long, split it further
            if len(para) > max_chunk_size:
                # Split by sentences
                sentences = re.split(r'(?<=[.!?])\s+', para)
                current_chunk = ""
                for sentence in sentences:
                    if len(current_chunk) + len(sentence) + 1 > max_chunk_size:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        # If single sentence is too long, hard split
                        if len(sentence) > max_chunk_size:
                            for i in range(0, len(sentence), max_chunk_size):
                                chunk = sentence[i:i + max_chunk_size].strip()
                                if chunk:
                                    chunks.append(chunk)
                            current_chunk = ""
                        else:
                            current_chunk = sentence
                    else:
                        current_chunk = (current_chunk + " " + sentence).strip()
            else:
                current_chunk = para
        else:
            current_chunk = (current_chunk + "\n\n" + para).strip()
    
    # Don't forget the last chunk
    if current_chunk:
        chunks.append(current_chunk.strip())
    
    # Filter out chunks that are too small (merge with previous if possible)
    final_chunks = []
    for chunk in chunks:
        if len(chunk) < min_chunk_size and final_chunks:
            # Merge with previous chunk if it won't exceed max
            if len(final_chunks[-1]) + len(chunk) + 2 <= max_chunk_size:
                final_chunks[-1] = final_chunks[-1] + "\n\n" + chunk
                continue
        if chunk:
            final_chunks.append(chunk)
    
    return final_chunks


def extract_names_from_text(text: str) -> List[str]:
    """
    Extract potential entity names from text.
    
    Looks for capitalized words that might be names.
    
    Args:
        text: Input text
        
    Returns:
        List of potential names
    """
    text = _safe_unicode(_require_str(text))
    # Filter common words that aren't names
    common_words = {
        'The', 'This', 'That', 'What', 'When', 'Where', 'How', 'Why',
        'Это', 'Что', 'Как', 'Где', 'Когда', 'Почему', 'Который'
    }
    
    # Appearance order, deduped: list(set(...)) made the same text yield
    # names in hash-randomised order across runs.
    seen = set()
    names = []
    for match in re.finditer(
            r"\b[А-ЯЁ][а-яё]+\b|\b[A-Z][a-z]+\b", text):
        name = match.group()
        if name not in common_words and len(name) > 1 and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def is_correction_text(text: str) -> bool:
    """
    Determine if text is a correction/update to previous information.
    
    Looks for markers like "это ошибка", "на самом деле", etc.
    
    Args:
        text: Input text
        
    Returns:
        True if text appears to be a correction
    """
    # Only explicit correction phrasing counts. Bare temporal/news words
    # ("теперь", "обновление", "update", "actually") used to flag ordinary
    # episodes as corrections and inflate their recall score (+0.5).
    text_lower = normalize_text(text)

    strong_markers = [
        "это ошибка",
        "была ошибка",
        "допустил ошибку",
        "неправильно",
        "раньше я говорил",
        "раньше я сказала",
        "раньше я сказал",
        "на самом деле",
        "правильно так",
        "не сотрудничает",
        "не занимается",
        "исправление",
        "исправляю",
        "коррекция",
        "в действительности",
        "correction",
        "that was wrong",
        "i was wrong",
        "my mistake",
    ]
    for marker in strong_markers:
        for match in re.finditer(rf"(?<!\w){re.escape(marker)}(?!\w)", text_lower):
            # "это не ошибка" / "не неправильно" asserts the opposite.
            prefix = text_lower[max(0, match.start() - 24):match.start()]
            # "not a correction" / "не является исправлением": only
            # articles/auxiliaries may sit between negation and marker,
            # so "я не знал это ошибка" still counts as a correction.
            if re.search(
                    r"(?<!\w)(не|нет|not|no|never)"
                    r"(\s+(a|an|the|is|was|really|является|являлось|"
                    r"было|была|быть|совсем|вовсе)){0,2}\s+$",
                    prefix):
                continue
            return True
    return False


# Banned/stop words for entity filtering
ENTITY_STOP_WORDS = {
    "project", "system", "data", "memory", "graph", "ai", "model",
    "user", "assistant", "chat", "summary", "context", "fact",
    "проект", "система", "данные", "память", "граф", "ии", "модель",
    "пользователь", "ассистент", "чат", "саммари", "контекст", "факт",
    "unknown", "none", "null"
}


def normalize_entity_name(name: str) -> str | None:
    """
    Normalize entity name for cross-layer linking.
    
    Args:
        name: Entity name
        
    Returns:
        Normalized name or None if invalid
    """
    if not isinstance(name, str) or not name:
        return None
    if len(name) > 512:
        # An entity name is an identity, not a document: unbounded names
        # were stored whole (100k chars verified).
        return None
    # A homoglyph twin ("pr\u043eject") bypassed the stop-word list and
    # minted a parallel entity; mixed confusable scripts are refused.
    if is_mixed_script_identifier(name):
        return None

    # Invisible format chars (zero-width, bidi) must not split one entity
    # into two normalized names, nor forge a distinct-looking twin.
    name = _strip_format(
        unicodedata.normalize("NFKC", _safe_unicode(_plain_str(name))))
    norm = name.lower().strip()
    
    # Cyrillic normalization
    norm = norm.replace('ё', 'е')
    
    # Remove punctuation (keep alphanumeric and spaces); underscore is a
    # word separator, so "my_project" and "my project" are one entity.
    norm = re.sub(r'[^\w\s]', '', norm.replace("_", " "))
    
    # Collapse whitespace
    norm = re.sub(r'\s+', ' ', norm).strip()
    
    # Check length and stop words
    if len(norm) < 3:
        return None
    
    if norm in ENTITY_STOP_WORDS:
        return None
    
    return norm
