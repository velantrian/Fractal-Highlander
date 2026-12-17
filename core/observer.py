"""Experimental Observer line for Fractal Highlander.

Velan's idea (2026-12-15): an LLM lacks an observing module that holds the
overall essence and knows where to look, instead of looking at everything at
once.  This module is that observer *outside* the weights: an EssenceState
(gist, goal, index/map, open questions, contradictions, provenance) plus a
planner that selects a small evidence subgraph/context under a budget.

Experimental and opt-in: nothing here changes existing retrieval, context
building or verification.  The observer selects where to look; it is not a
truth authority and never confirms claims by itself.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from dataclasses import dataclass, field
from core.text_utils import MC_VIRAMA_GLYPHS, word_tokens
from core.text_utils import IDENTITY_RARE_GLYPH_SKELETON

EXPERIMENTAL = True
_MAX_TEXT = 4_000
_MAX_ITEMS = 512
_MAX_KEYWORDS = 64
# Mark-script words stay whole via the central
# core.text_utils.word_tokens (continuation class from the
# distinct Mn/Mc marks present; parity with the former local
# copy probed 2026-12-16, 0 diffs on the corpus).  Token
# semantics in _tokens are this module's own and unchanged:
# fold, short-stopword and 1-char Wide/Fullwidth rules.
# C-speed invisible gate (per-char category scan cost ~18 ms per 100k
# evidence chars): Cc except \n\t, Cf, Cs, Zl, Zp, variation selectors
# and enclosing marks (invisible identity twins).
_INVISIBLE_RE = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff"
    "\u00ad\u0600-\u0605\u061c\u06dd\u070f\u0890\u0891\u08e2"
    "\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f"
    "\ufeff\ufff9-\ufffb\U000110bd\U000110cd\U00013430-\U0001343f"
    "\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0001"
    "\U000e0020-\U000e007f\ufe00-\ufe0f\U000e0100-\U000e01ef"
    "\u0488\u0489\u20d0-\u20f0\ua670-\ua672\ua674-\ua67d"
    # Blank glyphs, private-use, noncharacters and object replacement:
    # invisible in rendering, distinct in identity — twin places/labels.
    "\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180d\u180f\u2800\u303f\u3164"
    # Format-Mn (canonical core.text_utils.FORMAT_MN_GLYPHS): Egyptian
    # mirror/damaged + Khitan filler split words invisibly in gist.
    "\U00013440\U00013447-\U00013455\U00016fe4"
    # Egyptian full/half blank (Lo) + musical null notehead (So)
    # render as nothing (centre text_utils set): "place"+U+13441
    # minted a twin route and a blank alone attested an essence.
    "\U00013441\U00013442\U0001d159"
    "\ue000-\uf8ff\ufdd0-\ufdef\ufffc\ufffe\uffff"
    "\U000f0000-\U000ffffd\U00100000-\U0010fffd"
    "\U0001fffe\U0001ffff\U0002fffe\U0002ffff\U0003fffe\U0003ffff"
    "\U0004fffe\U0004ffff\U0005fffe\U0005ffff\U0006fffe\U0006ffff"
    "\U0007fffe\U0007ffff\U0008fffe\U0008ffff\U0009fffe\U0009ffff"
    "\U000afffe\U000affff\U000bfffe\U000bffff\U000cfffe\U000cffff"
    "\U000dfffe\U000dffff\U000efffe\U000effff"
    # Mc viramas / musical stems render as nothing: a twin gist, a
    # second contradiction position, a twin question beside the honest
    # spelling (ids were refused only accidentally, via mixed-script).
    "]"
    + "|[" + "".join(re.escape(c) for c in sorted(MC_VIRAMA_GLYPHS)) + "]")
# ASCII fast path: the full invisible class costs ~0.2 ms per
# 1k chars even on honest ASCII; inside ASCII only C0/DEL are
# invisible and NFKC is the identity (2026-12-16 profile: regex
# search was 1.8 s of a 2.9 s max-size plan).
_INVISIBLE_ASCII_RE = re.compile("[\x00-\x08\x0b-\x1f\x7f]")
_GRAPH_WORDS = {"graph", "path", "route", "node", "edge", "граф", "путь",
                "маршрут", "узел", "ребро", "связь", "связи"}
_MEMORY_WORDS = {"remember", "memory", "episode", "память", "эпизод",
                 "вспомни", "раньше"}
_DOC_WORDS = {"document", "doc", "source", "документ", "источник", "файл"}


def _isinstance_safe(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped
    # verbatim with its secret (2026-12-17 probe: every StageEntry
    # field, get/dependents id).  Sync pure classification, no await
    # point: a forged BaseException is just "not that type", i.e. an
    # honest refusal.  Same mirror as core/dedupe_review.
    try:
        return isinstance(value, types)
    except BaseException:
        return False


def _plain_str_rebuild(value):
    """Exact plain-str copy of a str(-subclass) value, or None.

    A stateful __class__ (str on the isinstance check, int after)
    made str.__len__/str.encode raise raw TypeError; classify-and-
    rebuild once, and a flip is an honest refusal, not a crash.
    """
    if type(value) is str:
        return value
    if not _isinstance_safe(value, str):
        return None
    try:
        return str.encode(value, "utf-8", "surrogatepass").decode(
            "utf-8", "surrogatepass")
    except (TypeError, ValueError):
        return None


def _plain_uncached(value, max_chars=_MAX_TEXT, fold_ws=False, verbatim=False):
    text = _plain_str_rebuild(value)
    if text is None or str.__len__(text) > max_chars:
        raise ValueError("expected bounded plain text")
    ascii_only = text.isascii()
    if (_INVISIBLE_ASCII_RE if ascii_only else _INVISIBLE_RE).search(text):
        raise ValueError("invisible characters are not allowed")
    # Unassigned code points (Cn) render as nothing/placeholder and
    # minted twin ids ("e1" beside "e1\u2065", 2026-12-16); the
    # enumerated regex cannot list every Cn range.
    if not ascii_only and any(
            unicodedata.category(ch) == "Cn" for ch in text):
        raise ValueError("invisible characters are not allowed")
    # Evidence/context text is verbatim (2026-12-17 probe): NFKC
    # silently rewrote the quoted source -- "dose 10² mg" rendered
    # as "dose 102 mg", "½" as "1⁄2", "①②" as "12", fullwidth
    # "［e1］" minted a forged "[e1]" context header.  Labels keep
    # canonicalising (identity/dedupe); a quote must not.
    cleaned = text.strip() if (ascii_only or verbatim) else \
        unicodedata.normalize("NFKC", text).strip()
    # NFKC can map a passing glyph into the invisible set (U+FFA0 ->
    # U+1160): the stored text then crashed plan()/apply() on
    # re-check.  Refuse at construction, on the stored form -- and
    # in verbatim mode on the NFKC form too, so a glyph that only
    # becomes invisible after folding is still refused, not stored.
    if not ascii_only and _INVISIBLE_RE.search(
            unicodedata.normalize("NFKC", cleaned) if verbatim
            else cleaned):
        raise ValueError("invisible characters are not allowed")
    if fold_ws:
        # Labels/positions/questions: "yes  always" beside
        # "yes always" attested a two-position contradiction and
        # a duplicate place selected twice (2026-12-16 probe).
        # Evidence text never folds: quotes stay verbatim.
        cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_chars:  # NFKC expansion must not bypass the cap
        raise ValueError("expected bounded plain text")
    return cleaned


@lru_cache(maxsize=8192)
def _plain_cached(text, max_chars, fold_ws, verbatim):
    return _plain_uncached(text, max_chars, fold_ws, verbatim)


def _plain(value, max_chars=_MAX_TEXT, fold_ws=False, verbatim=False):
    # plan() rebuilds (revalidates) all 512 index entries on every
    # question as anti-forgery; _plain is a pure function of its
    # arguments, so an exact plain str may reuse the validated
    # result (2026-12-17 profile: rebuild was ~74% of a max-size
    # plan, 35 ms -> 13 ms warm).  Exact type only into the cache,
    # same rule as _identity_key: a subclass with forged hash/eq
    # must not read or poison another text's validation.  Texts
    # over 512 chars (gist/evidence) stay uncached, bounding cache
    # memory; refusals raise on every call (exceptions not cached).
    # Cache-key arguments are validated exact first: a hostile
    # max_chars/fold_ws/verbatim object leaked its own hash/bool
    # BaseException (secret included) through the cache lookup
    # before any text check ran (2026-12-17 probe).
    if type(max_chars) is not int or max_chars < 0 \
            or type(fold_ws) is not bool or type(verbatim) is not bool:
        raise ValueError("expected bounded plain text")
    if type(value) is str and str.__len__(value) <= 512:
        return _plain_cached(value, max_chars, fold_ws, verbatim)
    return _plain_uncached(value, max_chars, fold_ws, verbatim)


@lru_cache(maxsize=8192)
def _has_visible_base_cached(text):
    return any(unicodedata.category(ch)[0] in "LN"
               or unicodedata.category(ch) == "So" for ch in text)


def _has_visible_base(text):
    """A letter/digit/symbol the reader can actually see.

    Invisible glyphs are already refused by _INVISIBLE_RE, but
    punctuation-only ("...", "///"), combining-only (U+0301) and
    currency-only ("$", "€", "£" — category Sc, not So) spellings
    still attested a phantom essence, label, contradiction position,
    question and evidence block.  Emoji (So), Cyrillic, "$100" and
    café (combining mark after a base) stay.

    Pure function of the text, so an exact plain str may reuse the
    verdict (2026-12-17 profile: ~2.5k calls per max-size plan,
    every label/keyword re-scanned per question).  Exact type only
    into the cache, same rule as _plain/_identity_key: a subclass
    with forged hash/eq must not read another text's verdict.
    """
    if type(text) is str and str.__len__(text) <= 512:
        return _has_visible_base_cached(text)
    return any(unicodedata.category(ch)[0] in "LN"
               or unicodedata.category(ch) == "So" for ch in text)


def _plain_visible(value, max_chars=_MAX_TEXT):
    text = _plain(value, max_chars, fold_ws=True)
    if text and not _has_visible_base(text):
        raise ValueError("text has no visible base")
    return text


def _plain_id_uncached(value, max_chars=256):
    """Single-line identity: no whitespace/control, no mixed look-alike
    scripts — a newline id forged evidence lines, a homoglyph id minted
    a twin place to look.  NFKC-unstable ids (fullwidth, ligature, NFD)
    are refused, not canonicalised into another identity; brackets and
    slashes are refused so an id cannot forge a rendered "[id]" block
    header or a path."""
    from core.text_utils import (
        IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_PATH_BRACKET_LOOKALIKES,
        IDENTIFIER_SEPARATOR_LOOKALIKES,
        MODEL_SEPARATOR_BOX_LOOKALIKES,
        has_identifier_dot_lookalike,
        has_non_ascii_decimal_digit,
        is_mixed_script_identifier,
    )
    stored = _plain_str_rebuild(value)
    if stored is not None:
        if unicodedata.normalize("NFKC", stored.strip()) != stored.strip():
            raise ValueError("identifier is not NFKC-stable")
    text = _plain(value, max_chars)
    if not text or any(ch.isspace() for ch in text):
        raise ValueError("identifier must be one non-empty token")
    if any(ch in text for ch in "[]/\\") or any(
            ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
            # Box/colon/dash separator twins (central registries):
            # render as "velan|x"/"velan:x"/"velan-x" yet keyed a
            # parallel id beside it (2026-12-16 probe).
            or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
            or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
            or ch in IDENTIFIER_COLON_LOOKALIKES for ch in text) \
            or has_identifier_dot_lookalike(text) \
            or has_non_ascii_decimal_digit(text):
        # Look-alike shapes (big solidus, lenticular brackets) render
        # as the same path / "[id]" header as the ASCII spellings.
        raise ValueError("identifier must not contain brackets or slashes")
    if set(text) <= {"."}:  # "." / ".." are path navigation, not identity
        raise ValueError("identifier must not be dot-only")
    if not _has_visible_base(text):  # "---"/"***" attest a phantom place
        raise ValueError("identifier has no visible base")
    if is_mixed_script_identifier(text):
        raise ValueError("identifier mixes look-alike scripts")
    return text


@lru_cache(maxsize=8192)
def _plain_id_cached(text, max_chars):
    return _plain_id_uncached(text, max_chars)


def _plain_id(value, max_chars=256):
    # Same pure-function cache as _plain: a max-size plan validates
    # ~500 excluded ids per question.  Exact plain str only; a
    # subclass twin takes the uncached path and is re-checked.
    if type(max_chars) is not int or max_chars < 0:
        raise ValueError("expected bounded plain text")
    if type(value) is str and str.__len__(value) <= 512:
        return _plain_id_cached(value, max_chars)
    return _plain_id_uncached(value, max_chars)


def _plain_tuple(values, max_items=_MAX_ITEMS):
    if _isinstance_safe(values, (str, bytes, dict)):
        raise ValueError("expected a sequence, not text/mapping")
    # Classify once and materialise through the base iterator: a
    # stateful __class__ flip made list.__iter__ raise raw TypeError.
    try:
        if _isinstance_safe(values, list):
            iterator = list.__iter__(values)
        elif _isinstance_safe(values, tuple):
            iterator = tuple.__iter__(values)
        else:
            raise ValueError("expected list/tuple")
        items = []
        for value in iterator:
            items.append(value)
            if len(items) > max_items:
                raise ValueError("too many items")
    except TypeError:
        raise ValueError("expected list/tuple") from None
    return tuple(items)



# Separator/dot twins folded only for dedupe identity: "yes<U+2010>always"
# beside "yes-always" attested a two-position contradiction that reads
# as one position twice (2026-12-16 probe). Stored text stays verbatim.
_TWIN_FOLD = str.maketrans({
    **{ch: "-" for ch in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
       "\u2043\ufe31\ufe32\ufe58\ufe63\uff0d"},
    **{ch: "_" for ch in "\u02cd\u2017\u203f\u2054\ufe4d\ufe4e\ufe4f\uff3f"},
    **{ch: "'" for ch in "\u2018\u2019\u02bc\u02b9\u2032\uff07\u201b\u2035"},
    **{ch: "," for ch in "\u201a\u201e"},
    **{ch: '"' for ch in "\u201c\u201d\u201f\u2033\u2036"},
    # Triple primes render as three apostrophes: without this row
    # "velan\u2034x" attested a second position beside "velan'''x"
    # (probed 2026-12-16).
    **{ch: "'''" for ch in "\u2034\u2037"},
    **{ch: "." for ch in "\u2027\u22c5\u2219\u2022\u2e31\u2e33\ua78f"
       "\u2024\u2025\u2026\ufe52\uff0e\uff65\u00b7\u30fb"},
})


# Cross-script homoglyph skeleton, dedupe identity only (stored text
# verbatim): "e1" (Latin) beside "\u04351" (Cyrillic) attested two
# visually identical places/positions in one index/contradiction
# (2026-12-16 probe); the within-id mixed-script check cannot see
# across ids, and fold_seen_lookalikes deliberately leaves Cyrillic
# alone for honest Russian text.  Only letters with a Latin twin.
_SKELETON = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0455": "s",
    "\u0456": "i", "\u0458": "j", "\u04bb": "h",
    "\u03b1": "a", "\u03bf": "o", "\u03c1": "p", "\u03c4": "t",
    "\u03c5": "u", "\u03c7": "x", "\u03b9": "i", "\u03ba": "k",
    "\u03bd": "v", "\u03c9": "w", "\u03b5": "e", "\u03b7": "n",
})


_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K",
    "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
    "\u0421": "C", "\u0422": "T", "\u0425": "X", "\u0405": "S",
    "\u0406": "I", "\u0408": "J",
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0397": "H",
    "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N",
    "\u039f": "O", "\u03a1": "P", "\u03a4": "T", "\u03a7": "X",
    "\u0396": "Z",
})


# Same-script skeleton, dedupe identity only: "l1" / "I1" / "11" and
# "O0" / "00" attested two visually identical places in one index, and
# selected "l1" beside excluded "I1" hid the overlap (2026-12-16
# probe). Only the classic single-glyph twins l/I/1 and O/0 fold;
# S/5, Z/2, B/8 stay distinct (readably different in ordinary fonts),
# and multi-glyph rn/m, cl/d are not folded. Applied after _SKELETON
# so Cyrillic/Greek twins landing on i/o fold in the same chain.
_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


@lru_cache(maxsize=8192)
def _identity_key_cached(text):
    return text.translate(_SKELETON_UPPER).casefold() \
        .translate(_TWIN_FOLD).translate(_SKELETON) \
        .translate(_SAME_SCRIPT)


def _identity_key(text):
    # Exact plain str only into the cache: a subclass with forged
    # hash/eq must not poison or read another identity's key.  Every
    # internal caller passes _plain()-stored text; the uncached path
    # keeps the original semantics for anything else.  plan() over a
    # 512-entry index asked for ~7k identity keys, mostly repeats of
    # ids/labels/keywords already keyed at construction (2026-12-16).
    if type(text) is str:
        return _identity_key_cached(text)
    return text.translate(_SKELETON_UPPER).casefold() \
        .translate(_TWIN_FOLD).translate(_SKELETON) \
        .translate(_SAME_SCRIPT)


def _text_tuple(values, max_items=128):
    seen, out = set(), []
    supplied = _plain_tuple(values, max_items)
    for value in supplied:
        text = _plain(value, 1_000, fold_ws=True)
        key = _identity_key(text)
        if text and _has_visible_base(text) and key not in seen:
            # repeats and punctuation/combining-only phantoms are not
            # extra evidence, questions, provenance or positions
            seen.add(key)
            out.append(text)
    if supplied and not out:
        # A provenance/keywords/questions tuple made only of phantoms
        # silently became empty, indistinguishable from "none was
        # supplied" (2026-12-16 probe): honest refusal beats quietly
        # losing the record.  Mixed phantom+real still drops only the
        # phantom, as before.
        raise ValueError("text tuple has no visible entry")
    return tuple(out)


# Two-letter function words are not a place to look; two-letter content
# (ИИ, AI, v6, CJK words) is.  Probed 2026-12-16: "Что такое ИИ?" and
# "What is AI?" planned unknown over an index literally keyed ИИ/AI,
# because every token under three characters was dropped.
_SHORT_STOPWORDS = {
    "не", "да", "но", "на", "из", "от", "до", "по", "за", "он", "мы",
    "вы", "то", "же", "бы", "ли", "ей", "им", "их", "or", "to", "of",
    "in", "on", "at", "is", "it", "be", "do", "no", "so", "up", "if",
    "me", "my", "we", "he", "an", "as", "by",
}


# Search folding only (never identity/storage): writers routinely drop
# ё and diacritics -- "елка" for ёлка, "еще" for ещё, "cafe" for café,
# "Bücher" is the plural of Buch.  Folding both sides lets the place
# be found; the verifier still decides what is true.
_FOLD = str.maketrans({
    "ё": "е", "ä": "a", "ö": "o", "ü": "u", "à": "a", "á": "a",
    "â": "a", "ã": "a", "å": "a", "è": "e", "é": "e", "ê": "e",
    "ë": "e", "ì": "i", "í": "i", "î": "i", "ï": "i", "ò": "o",
    "ó": "o", "ô": "o", "õ": "o", "ù": "u", "ú": "u", "û": "u",
    "ý": "y", "ÿ": "y", "ñ": "n", "ç": "c", "ş": "s", "ğ": "g",
    "ı": "i", "ø": "o", "đ": "d", "ł": "l",
})


@lru_cache(maxsize=8192)
def _fold(token):
    return token.casefold().translate(_FOLD)


def _tokens(text):
    # Unicode letters (German ß/ä, Greek, CJK), not only Latin/Cyrillic.
    out = set()
    for token in word_tokens(text):
        folded = _fold(token)
        if len(token) >= 3 or (
                len(token) == 2 and folded not in _SHORT_STOPWORDS) or (
                # One ideograph/kana/hangul syllable is a whole word
                # (猫, 犬, あ, 한): dropping every 1-char token planned
                # unknown over an index literally keyed by that word
                # (2026-12-16 probe).  East-asian Wide/Fullwidth only,
                # so a lone Latin/Cyrillic letter or digit stays noise.
                len(token) == 1
                and unicodedata.east_asian_width(token) in "WF"):
            out.add(folded)
    return out


@lru_cache(maxsize=4096)
def _entry_tokens_cached(label, keywords):
    return frozenset(_tokens(label) | {
        t for kw in keywords for t in _tokens(kw)})


def _entry_tokens(entry):
    # Re-planning the same essence (fast answer, then background
    # verification) re-tokenised every label and keyword each time:
    # 2,048 word_tokens calls for a 512-entry index (2026-12-16
    # profile).  Exact plain fields only into the cache, so a forged
    # subclass hash/eq cannot read another entry's tokens; the index
    # text itself is already held by the state.  Question and gist
    # are never cached.
    label, keywords = entry.label, entry.keywords
    if type(label) is str and type(keywords) is tuple and all(
            type(kw) is str for kw in keywords):
        return _entry_tokens_cached(label, keywords)
    return _tokens(label) | {t for kw in keywords for t in _tokens(kw)}


# Inflection tails only: two tokens match when they share a stem of at
# least four characters and whatever follows the stem on BOTH sides is
# a known ending.  Probed 2026-12-16: exact-token matching planned
# unknown for "Что в памяти?", "документов", "documents", "memories"
# over an index keyed память/документ/document/memory — the observer
# knew the place and still did not look there.  A bare common-prefix
# rule would also match памятник (monument) to память, graphic to
# graph and memorial to memory; those tails (ник, ic, ial) are not
# inflections, so they stay unmatched.  This only selects where to
# look; the verifier still decides what is true.
_INFLECTION_TAILS = {
    "", "а", "у", "е", "и", "о", "ы", "ь", "я", "ю", "й",
    "ов", "ев", "ам", "ям", "ах", "ях", "ом", "ем", "ой", "ей",
    "ою", "ею", "ого", "его", "ому", "ему", "ым", "им", "ых", "их",
    "л", "ла", "ло", "ли", "ть", "ти", "ет", "ут", "ют", "ешь",
    "ает", "ать", "ают", "ал", "ала", "али",
    # Adjective endings: красивый/красивая, большой/большая.
    "ый", "ий", "ая", "яя", "ое", "ее", "ые", "ие", "ую", "юю",
    "s", "es", "ies", "y", "ing", "ed", "er", "ers", "est", "en",
    "e", "n",  # German plurals: Dokument/Dokumente, Frau/Frauen
}

# Three-letter Cyrillic stems take case tails directly (лес/леса,
# дом/дома, путь/пути, кот/коты).  Soft tails я/ю are excluded so a
# name like Соня does not select the сон entry; Latin three-letter
# stems stay exact-only (car/care must not match).
_SHORT_STEM_TAILS = {
    "", "а", "у", "е", "и", "о", "ы", "ов", "ев", "ам", "ям",
    "ах", "ях", "ом", "ем", "ой", "ей", "ь",
}

# Irregular/suppletive forms no tail rule can reach.  Exact forms
# only: childhood, personality, материал and временный are not in
# any group and stay unmatched.
_IRREGULAR_GROUPS = (
    {"child", "children"}, {"person", "people"}, {"man", "men"},
    {"woman", "women"}, {"foot", "feet"}, {"tooth", "teeth"},
    {"goose", "geese"}, {"mouse", "mice"}, {"index", "indices"},
    {"analysis", "analyses"}, {"datum", "data"},
    {"criterion", "criteria"}, {"phenomenon", "phenomena"},
    {"человек", "люди", "людей", "людям", "людьми"},
    {"год", "лет", "года", "годы", "годов"},
    {"время", "времени", "времена", "времен", "временам"},
    {"имя", "имени", "имена", "имен", "именам"},
    {"мать", "матери", "матерей", "матерям"},
    {"дочь", "дочери", "дочерей", "дочерям"},
    {"друг", "друзья", "друзей", "друзьям", "друзьями"},
    {"брат", "братья", "братьев", "братьям"},
    {"сын", "сыновья", "сыновей", "сыновьям"},
    {"хороший", "лучше", "лучший"}, {"плохой", "хуже", "худший"},
    {"много", "больше"}, {"мало", "меньше"},
)
_IRREGULAR_CANON = {}
for _group in _IRREGULAR_GROUPS:
    _canon = min(_group)
    for _form in _group:
        _IRREGULAR_CANON[_form] = _canon
del _group, _canon, _form

_CYRILLIC_VOWELS = set("аеиоуыэюя")
_CYRILLIC_CONSONANTS = set("бвгджзйклмнпрстфхцчшщ")


@lru_cache(maxsize=8192)
def _fleeting_stem(token):
    """Stem with a fleeting vowel removed, or None.

    узел/узла, день/дня, конец/конца, уровень/уровня, сон/сна: the
    е/о of the last syllable drops in every other form, so no common
    prefix reaches it.  Only the original token is reduced (never a
    tail-stripped stem), so Соня does not collapse into сон.
    """
    if len(token) >= 3 and token[-2] in "ео" and \
            token[-1] in _CYRILLIC_CONSONANTS and \
            token[-3] in _CYRILLIC_CONSONANTS:
        return token[:-2] + token[-1]
    if len(token) >= 4 and token[-1] == "ь" and token[-3] in "ео" and \
            token[-2] in _CYRILLIC_CONSONANTS and \
            token[-4] in _CYRILLIC_CONSONANTS:
        return token[:-3] + token[-2:]
    return None


@lru_cache(maxsize=8192)
def _stem_form(token):
    """Token minus its longest known inflection tail (stem >= 2)."""
    best = token
    for tail in _INFLECTION_TAILS:
        if tail and token.endswith(tail) and \
                len(token) - len(tail) >= 2 and \
                len(token) - len(tail) < len(best):
            best = token[:len(token) - len(tail)]
    return best


def _token_match(left, right):
    left, right = _fold(left), _fold(right)
    if left == right:
        return True
    canon = _IRREGULAR_CANON.get(left)
    if canon is not None and canon == _IRREGULAR_CANON.get(right):
        return True
    stem = 0
    for a, b in zip(left, right):
        if a != b:
            break
        stem += 1
    if stem >= 4 and left[stem:] in _INFLECTION_TAILS \
            and right[stem:] in _INFLECTION_TAILS:
        return True
    if stem == 3 and all(
            "а" <= ch <= "я" for ch in left[:3]) and \
            left[3:] in _SHORT_STEM_TAILS and \
            right[3:] in _SHORT_STEM_TAILS:
        return True
    # Fleeting vowel: one side reduces (узел -> узл), the other side
    # is an inflected form whose stem is that reduction (узла -> узл).
    for reduced, other in ((_fleeting_stem(left), right),
                           (_fleeting_stem(right), left)):
        if reduced is not None and _stem_form(other) != other and \
                _stem_form(other) in (reduced, _stem_form(reduced)):
            return True
    return False


@lru_cache(maxsize=8192)
def _match_keys(token):
    """Bucket keys that must cover every _token_match true pair.

    Stem keys (token minus each known inflection tail it carries),
    not prefixes: prefix buckets collapsed every "aaaa..." token
    into one bucket and plan() paid a quadratic candidate scan
    inside its own caps (~2 s/entry adversarial, 2026-12-16 probe).
    A stem-rule match shares the exact stem both sides strip to;
    fleeting/irregular matches share their reduction/canon keys.
    Candidates are still verified by _token_match itself.
    """
    token = _fold(token)
    keys = {token}
    for tail in _INFLECTION_TAILS | _SHORT_STEM_TAILS:
        if tail and token.endswith(tail) and \
                len(token) - len(tail) >= 3:
            keys.add(token[:len(token) - len(tail)])
    reduced = _fleeting_stem(token)
    if reduced is not None:
        keys.add(reduced)
        keys.add(_stem_form(reduced))
    keys.add(_stem_form(token))
    canon = _IRREGULAR_CANON.get(token)
    if canon is not None:
        keys.add("\0" + canon)
    return frozenset(keys)


def _hit_index(tokens):
    """Folded token set + stem buckets, built once per token set.

    plan() scored every index entry against the same question and
    essence tokens, and _token_hits rebuilt these buckets for each
    of the 512 entries (2026-12-16 profile).
    """
    folded = frozenset(_fold(t) for t in tokens)
    buckets = {}
    for token in folded:
        for key in _match_keys(token):
            buckets.setdefault(key, []).append(token)
    # Per-index verdict memo: plan() asks the same question index
    # about every entry, and entry vocabulary repeats heavily across
    # a 512-entry index, so each distinct non-exact token is matched
    # once per plan instead of once per entry carrying it
    # (2026-12-17 profile: _hits_from_index was the top cost).
    # The memo lives and dies with this index; exact plain tokens
    # only, so no forged hash/eq can read another token's verdict.
    return folded, buckets, {}


def _hits_from_index(index, entry_tokens, *, folded=False):
    question_tokens, buckets, memo = index
    if not folded:
        entry_tokens = {_fold(t) for t in entry_tokens}
    exact = question_tokens & entry_tokens
    hits = len(exact)
    for token in entry_tokens - exact:
        if type(token) is str:
            verdict = memo.get(token)  # bool stored; None = miss
            if verdict is None:
                candidates = {c for key in _match_keys(token)
                              for c in buckets.get(key, ())}
                verdict = any(_token_match(token, candidate)
                              for candidate in candidates)
                memo[token] = verdict
        else:
            candidates = {c for key in _match_keys(token)
                          for c in buckets.get(key, ())}
            verdict = any(_token_match(token, candidate)
                          for candidate in candidates)
        if verdict:
            hits += 1
    return hits


def _token_hits(question_tokens, entry_tokens):
    """Entry tokens the question names, exact or inflected.

    Bucketed by stem keys (see _match_keys) so a 512-entry index
    does not pay a quadratic token comparison per plan.
    """
    return _hits_from_index(_hit_index(question_tokens), entry_tokens)


def _route_hit(question_tokens, route_words):
    return _token_hits(question_tokens, route_words) > 0


def _index_entry_fields_uncached(entry_id, kind, label, keywords,
                                 source_ref):
    entry_id = _plain_id(entry_id)
    kind = _plain(kind, 64).casefold()
    if kind not in {"subgraph", "memory", "document", "operator", "claim"}:
        raise ValueError("unknown index kind")
    label = _plain_visible(label, 1_000)
    keywords = _text_tuple(keywords, _MAX_KEYWORDS)
    source_ref = _plain_visible(source_ref, 1_000)
    if not entry_id or not label:
        raise ValueError("entry_id and label are required")
    return entry_id, kind, label, keywords, source_ref


@lru_cache(maxsize=4096)
def _index_entry_fields_cached(entry_id, kind, label, keywords,
                               source_ref):
    return _index_entry_fields_uncached(
        entry_id, kind, label, keywords, source_ref)


def _entry_fields_cacheable(fields):
    # Bounded exact plain fields only: cache memory stays bounded
    # (4096 entries of short labels/keywords) and no forged hash/eq
    # or hostile __len__/__iter__ can reach the cache lookup.
    entry_id, kind, label, keywords, source_ref = fields
    return (type(entry_id) is str and str.__len__(entry_id) <= 256
            and type(kind) is str and str.__len__(kind) <= 64
            and type(label) is str and str.__len__(label) <= 512
            and type(source_ref) is str
            and str.__len__(source_ref) <= 512
            and type(keywords) is tuple
            and tuple.__len__(keywords) <= _MAX_KEYWORDS
            and all(type(kw) is str and str.__len__(kw) <= 512
                    for kw in keywords))


@dataclass(frozen=True)
class IndexEntry:
    """One place the observer may look: subgraph, memory, document, tool."""
    entry_id: str
    kind: str  # subgraph | memory | document | operator | claim
    label: str
    keywords: tuple = ()
    source_ref: str = ""

    def __post_init__(self):
        # plan() rebuilds all 512 entries per question as anti-forgery;
        # validation is a pure function of the exact plain fields, so a
        # previously validated field tuple may reuse its normalised
        # form (2026-12-17 profile: rebuild ~half of a 12.5 ms warm
        # max-size plan).  Exact plain types only into the cache (a
        # subclass with forged hash/eq revalidates uncached), the
        # normalised fields are stored on a fresh entry every time
        # (no shared mutable entry across states), and a forged
        # mutation changes the key, so it misses and revalidates.
        fields = (self.entry_id, self.kind, self.label,
                  self.keywords, self.source_ref)
        if _entry_fields_cacheable(fields):
            fields = _index_entry_fields_cached(*fields)
        else:
            fields = _index_entry_fields_uncached(*fields)
        for name, value in zip(
                ("entry_id", "kind", "label", "keywords", "source_ref"),
                fields):
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class Contradiction:
    topic: str
    positions: tuple
    decided_by: str = ""

    def __post_init__(self):
        object.__setattr__(self, "topic", _plain_visible(self.topic, 1_000))
        object.__setattr__(self, "positions", _text_tuple(self.positions, 16))
        object.__setattr__(self, "decided_by", _plain_visible(self.decided_by, 256))
        if not self.topic:  # an unattributed contradiction decides nothing
            raise ValueError("contradiction topic is required")
        if len(self.positions) < 2:  # after casefold dedupe in _text_tuple
            raise ValueError("a contradiction needs at least two positions")


@dataclass(frozen=True)
class EssenceState:
    """The held essence: gist + goal + map/index, not the whole corpus."""
    owner: str
    scope: str
    gist: str
    goal: str
    index: tuple = ()
    open_questions: tuple = ()
    contradictions: tuple = ()
    provenance: tuple = ()
    version: int = 1
    updated_at: str = ""

    def __post_init__(self):
        object.__setattr__(self, "owner", _plain_id(self.owner))
        object.__setattr__(self, "scope", _plain_id(self.scope))
        object.__setattr__(self, "gist", _plain_visible(self.gist))
        object.__setattr__(self, "goal", _plain_visible(self.goal))
        index = _plain_tuple(self.index)
        if any(type(e) is not IndexEntry for e in index):
            raise ValueError("index entries must be exact IndexEntry")
        # Rebuild from stored fields: a frozen entry mutated via
        # object.__setattr__ must not attest essence over a forged id
        # or label (plan() already rebuilt; the state itself did not).
        index = tuple(IndexEntry(e.entry_id, e.kind, e.label,
                                 e.keywords, e.source_ref)
                      for e in index)
        ids = [_identity_key(e.entry_id) for e in index]
        if len(set(ids)) != len(ids):  # case twins are one identity
            raise ValueError("duplicate index entry_id")
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "open_questions",
                           _text_tuple(self.open_questions))
        contradictions = _plain_tuple(self.contradictions, 128)
        if any(type(c) is not Contradiction for c in contradictions):
            raise ValueError("contradictions must be exact Contradiction")
        contradictions = tuple(
            Contradiction(c.topic, c.positions, c.decided_by)
            for c in contradictions)
        contra_keys = [
            (_identity_key(c.topic),
             tuple(sorted(_identity_key(p)
                          for p in c.positions)))
            for c in contradictions]
        if len(set(contra_keys)) != len(contra_keys):
            raise ValueError("duplicate contradiction")
        object.__setattr__(self, "contradictions", contradictions)
        object.__setattr__(self, "provenance", _text_tuple(self.provenance))
        if type(self.version) is not int or not 1 <= self.version <= 10**9:
            raise ValueError("version must be a bounded plain int")
        updated_at = _plain(self.updated_at, 128)
        if updated_at:  # a garbage stamp must not attest freshness
            from datetime import datetime, timedelta, timezone
            from core.datetime_utils import normalize_dt
            # Central contract: bare fromisoformat stored twin spellings
            # ("-00:00" unknown offset, "+00:60", week without weekday)
            # verbatim as a freshness stamp (2026-12-16). Naive/date
            # stamps still mean UTC.
            parsed = normalize_dt(updated_at)
            if parsed is None:
                raise ValueError("updated_at must be ISO date/datetime")
            if parsed > datetime.now(timezone.utc) + timedelta(days=1):
                # A future stamp attests freshness that has not happened.
                raise ValueError("updated_at must not be in the future")
        object.__setattr__(self, "updated_at", updated_at)
        if not self.owner or not self.scope or not self.gist or not self.goal:
            raise ValueError("owner, scope, gist and goal are required")

    def revise(self, *, gist=None, goal=None, add_questions=(),
               add_contradictions=(), add_provenance=(), updated_at=""):
        """New version; old essence is superseded, never silently mutated."""
        return EssenceState(
            owner=self.owner, scope=self.scope,
            gist=self.gist if gist is None else gist,
            goal=self.goal if goal is None else goal,
            index=self.index,
            open_questions=self.open_questions + _plain_tuple(add_questions),
            contradictions=self.contradictions + _plain_tuple(add_contradictions, 128),
            provenance=self.provenance + _plain_tuple(add_provenance),
            version=self.version + 1, updated_at=updated_at)


def _id_tuple(values, max_items=_MAX_ITEMS):
    ids = tuple(_plain_id(v) for v in _plain_tuple(values, max_items))
    if len({_identity_key(i) for i in ids}) != len(ids):
        raise ValueError("duplicate ids")
    return ids


@dataclass(frozen=True)
class ObserverPlan:
    question: str
    selected_ids: tuple
    excluded_ids: tuple
    routes: tuple
    budget_chars: int
    status: str  # planned | unknown
    reason: str = ""

    def __post_init__(self):
        # A directly forged plan previously rendered foreign lines twice
        # under a 10**9 budget with status ok.
        object.__setattr__(self, "question", _plain_visible(self.question))
        object.__setattr__(self, "selected_ids", _id_tuple(self.selected_ids))
        object.__setattr__(self, "excluded_ids", _id_tuple(self.excluded_ids))
        if {_identity_key(i) for i in self.selected_ids} & {
                _identity_key(i) for i in self.excluded_ids}:
            raise ValueError("selected and excluded overlap")
        object.__setattr__(self, "routes", _text_tuple(self.routes, 32))
        if not set(self.routes) <= {"graph_operator", "memory", "document",
                                    "subgraph", "operator", "claim",
                                    "verifier"}:
            # A forged plan must not attest an arbitrary route
            # (admin_delete, a newline-forged line) as observer routing.
            raise ValueError("unknown plan route")
        if "verifier" not in self.routes:
            # The observer selects where to look; it never routes around
            # verification, and a forged plan must not attest that it did.
            raise ValueError("plan routes must include verifier")
        if not self.question:
            raise ValueError("plan question is required")
        if type(self.budget_chars) is not int or not 0 <= self.budget_chars <= 10**7:
            raise ValueError("budget_chars must be bounded plain int")
        status = _plain(self.status, 64).casefold()
        if status not in {"planned", "unknown"}:
            raise ValueError("unknown plan status")
        if status == "planned" and (not self.selected_ids
                                    or self.budget_chars == 0):
            raise ValueError("planned needs a place to look and a budget")
        if status == "planned" and self.budget_chars < min(
                len(entry_id) + 4 for entry_id in self.selected_ids):
            # The smallest renderable block is "[id] x" (len(id)+4):
            # budget 1..5 for id "e1" attested planned while apply()
            # could only ever omit everything (2026-12-16 probe).
            raise ValueError("planned budget fits no evidence block")
        if status == "unknown" and self.selected_ids:
            raise ValueError("unknown plan selects nothing")
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "reason", _plain_visible(self.reason, 1_000))


@dataclass(frozen=True)
class ObserverContext:
    text: str
    selected_ids: tuple
    omitted_ids: tuple
    chars: int
    status: str  # ok | unknown | truncated

    def __post_init__(self):
        object.__setattr__(self, "text",
                           _plain(self.text, 10**7, verbatim=True))
        object.__setattr__(self, "selected_ids", _id_tuple(self.selected_ids))
        object.__setattr__(self, "omitted_ids", _id_tuple(self.omitted_ids))
        if {_identity_key(i) for i in self.selected_ids} & {
                _identity_key(i) for i in self.omitted_ids}:
            raise ValueError("selected and omitted overlap")
        if type(self.chars) is not int or self.chars != len(self.text):
            raise ValueError("chars must match text")
        # Bind text to selected_ids: block headers (non-indented lines)
        # must be exactly "[selected_id] ..." in order.  A context that
        # attests ok/truncated/unknown over foreign or extra blocks, or
        # over no blocks, is a forgery, not evidence.
        headers = [line for line in self.text.split("\n")
                   if line and not line.startswith("  ")] if self.text else []
        if len(headers) != len(self.selected_ids) or any(
                not header.startswith(f"[{entry_id}] ")
                or len(header) == len(entry_id) + 3
                for header, entry_id in zip(headers, self.selected_ids)):
            raise ValueError("context text does not match selected_ids")
        # Each rendered block's evidence (header tail + indented
        # continuation) needs a visible base: "[e1] ..." attested ok
        # over evidence the reader cannot inspect.
        blocks, current = [], None
        for line in self.text.split("\n") if self.text else []:
            if line and not line.startswith("  "):
                current = [line.split("] ", 1)[1] if "] " in line else ""]
                blocks.append(current)
            elif current is not None:
                current.append(line)
        if any(not _has_visible_base("\n".join(block)) for block in blocks):
            raise ValueError("context evidence has no visible base")
        status = _plain(self.status, 64).casefold()
        if status not in {"ok", "unknown", "truncated"}:
            raise ValueError("unknown context status")
        if status == "ok" and (not self.selected_ids or self.omitted_ids):
            raise ValueError("ok needs selected and nothing omitted")
        if status == "truncated" and (not self.selected_ids
                                      or not self.omitted_ids):
            raise ValueError("truncated needs rendered and omitted evidence")
        if status == "unknown" and self.selected_ids and not self.omitted_ids:
            raise ValueError("unknown with rendered evidence needs omitted ids")
        object.__setattr__(self, "status", status)


class ObserverPlanner:
    """Choose where to look from essence + question, under a budget."""

    def __init__(self, *, max_selected=12):
        if type(max_selected) is not int or not 1 <= max_selected <= 128:
            raise ValueError("max_selected must be bounded plain int")
        self.max_selected = max_selected

    def plan(self, question, state, *, budget_chars=8_000):
        if type(state) is not EssenceState:
            raise ValueError("state must be exact EssenceState")
        # The planner is not frozen: a mutated max_selected must not
        # silently widen the small context the observer exists to keep.
        if type(self.max_selected) is not int or not 1 <= self.max_selected <= 128:
            raise ValueError("max_selected must be bounded plain int")
        index = _plain_tuple(state.index)
        if any(type(e) is not IndexEntry for e in index):
            raise ValueError("index entries must be exact IndexEntry")
        contradictions = _plain_tuple(state.contradictions, 128)
        if any(type(c) is not Contradiction for c in contradictions):
            raise ValueError("contradictions must be exact Contradiction")
        # Rebuild from stored fields: a frozen state mutated via
        # object.__setattr__ must not plan from forged essence/index.
        # EssenceState.__post_init__ already rebuilds every entry and
        # contradiction from its stored fields, so pre-rebuilding them
        # here validated each of up to 512 entries twice per plan for
        # the identical result (2026-12-16 profile: rebuild dominated
        # plan()).  Pass the exact-type-checked tuples through and let
        # the state rebuild once.
        state = EssenceState(
            owner=state.owner, scope=state.scope, gist=state.gist,
            goal=state.goal, index=index,
            open_questions=state.open_questions,
            contradictions=contradictions,
            provenance=state.provenance, version=state.version,
            updated_at=state.updated_at)
        question = _plain_visible(question)
        if not question:
            raise ValueError("question is required")
        if type(budget_chars) is not int or not 0 <= budget_chars <= 10**7:
            raise ValueError("budget_chars must be bounded plain int")
        q_tokens = _tokens(question)
        q_index = _hit_index(q_tokens)
        essence_index = _hit_index(_tokens(state.gist + " " + state.goal))
        scored = []
        for entry in state.index:
            entry_tokens = _entry_tokens(entry)
            # _entry_tokens are already folded by _tokens.
            question_hits = _hits_from_index(
                q_index, entry_tokens, folded=True)
            # Essence ranks places to look; it must not invent relevance
            # for a question that matches nothing in the index, nor bury
            # a stronger question match under an essence favourite:
            # question hits dominate, essence only breaks ties.  Essence
            # hits are only a tie-break, so entries the question does
            # not name never need them computed.
            if question_hits:
                essence_hits = _hits_from_index(
                    essence_index, entry_tokens, folded=True)
                scored.append((question_hits, essence_hits, entry.entry_id,
                               entry.kind, entry))
        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        # Identical label+keywords+kind+source under fresh ids is one
        # place repeated; same label from another source/kind is
        # different evidence and keeps its route/provenance: keep the
        # best, let diverse entries in.  Shape identity is skeleton
        # identity, same as entry_id / contradiction / keyword dedupe:
        # casefold alone let one place respelled ace/асе, ep1/epl,
        # epO/ep0 (label, keywords or source) fill two selection slots
        # and bury a diverse place (2026-12-16 probe).  Stored text
        # verbatim.  Shapes are keyed lazily in ranked order and the
        # scan stops once max_selected diverse places are kept:
        # keying all 512 shapes to select twelve was wasted work.
        seen_shapes, deduped = set(), []
        for item in scored:
            entry = item[4]
            shape = (_identity_key(entry.label),
                     frozenset(_identity_key(k) for k in entry.keywords),
                     item[3], _identity_key(entry.source_ref))
            if shape not in seen_shapes:
                seen_shapes.add(shape)
                deduped.append(item)
                if len(deduped) >= self.max_selected:
                    break
        scored = deduped
        selected = tuple(item[2] for item in scored)
        selected_set = set(selected)
        excluded = tuple(e.entry_id for e in state.index
                         if e.entry_id not in selected_set)
        routes = []
        if _route_hit(q_tokens, _GRAPH_WORDS):
            routes.append("graph_operator")
        if _route_hit(q_tokens, _MEMORY_WORDS):
            routes.append("memory")
        if _route_hit(q_tokens, _DOC_WORDS):
            routes.append("document")
        routes.extend(sorted({item[3] for item in scored[:self.max_selected]}))
        routes.append("verifier")
        routes = list(dict.fromkeys(routes))
        if not selected or budget_chars < min(
                len(entry_id) + 4 for entry_id in selected):
            # A budget below the smallest "[id] x" block can render
            # nothing: honest unknown, not a planned-impossible plan.
            return ObserverPlan(question, (),
                                tuple(e.entry_id for e in state.index),
                                tuple(routes), budget_chars, "unknown",
                                "essence index has no matching place to look"
                                if not selected else
                                "budget_chars is zero"
                                if budget_chars == 0 else
                                "budget_chars fits no evidence block")
        return ObserverPlan(question, selected, excluded, tuple(routes),
                            budget_chars, "planned")

    def apply(self, plan, lines):
        """Render only planned evidence lines within budget.

        ``lines`` maps entry_id -> evidence text.  Missing planned lines make
        the context unknown rather than silently complete.
        """
        if type(plan) is not ObserverPlan:
            raise ValueError("plan must be exact ObserverPlan")
        plan = ObserverPlan(plan.question, plan.selected_ids,
                            plan.excluded_ids, plan.routes,
                            plan.budget_chars, plan.status, plan.reason)
        if type(lines) is not dict:
            raise ValueError("lines must be exact dict")
        if dict.__len__(lines) > 4096:
            raise ValueError("too many evidence lines")
        # Exact plain-str keys only: an EqStr key with forged hash/eq
        # previously delivered foreign evidence under a planned id.
        lines = {k: v for k, v in dict.items(lines) if type(k) is str}
        rendered, selected, omitted = [], [], []
        used = 0
        missing = False
        for entry_id in plan.selected_ids:
            raw = dict.get(lines, entry_id)
            if raw is None:
                missing = True
                omitted.append(entry_id)
                continue
            raw_plain = _plain_str_rebuild(raw)
            if raw_plain is not None \
                    and str.__len__(raw_plain) > plan.budget_chars:
                # Over budget is omitted, never a crash; in-budget
                # evidence may exceed the old fixed 100k cap.
                omitted.append(entry_id)
                continue
            try:
                text = _plain(raw, max(100_000, plan.budget_chars),
                              verbatim=True)
            except ValueError:
                # One poisoned/stale evidence line (invisible glyph,
                # non-text) is missing evidence, not a crash that
                # loses every good line (2026-12-16 probe).
                missing = True
                omitted.append(entry_id)
                continue
            if not text or not _has_visible_base(text):
                # empty/punctuation-only evidence is missing, not a block
                missing = True
                omitted.append(entry_id)
                continue
            # Continuation lines are indented: evidence text must not
            # forge another entry's "[id] ..." line in the context.
            block = f"[{entry_id}] " + text.replace("\n", "\n  ")
            if used + len(block) > plan.budget_chars:
                omitted.append(entry_id)
                continue
            rendered.append(block)
            selected.append(entry_id)
            used += len(block) + 1
        status = "unknown" if missing or not selected else (
            "truncated" if omitted else "ok")
        text = "\n".join(rendered)
        return ObserverContext(text, tuple(selected), tuple(omitted),
                               len(text), status)
