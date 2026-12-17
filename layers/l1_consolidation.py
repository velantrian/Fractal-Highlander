import asyncio
import hashlib
import math
import re
import sys
import unicodedata
from datetime import datetime, timedelta, timezone

from core import get_graphiti_client
from core.config import get_config
from core.datetime_utils import normalize_dt
from core.instance import get_instance_user_id
from core.memory_ops import MemoryOps
from core.text_utils import fold_seen_lookalikes, is_mixed_script_identifier, MC_VIRAMA_GLYPHS, safe_type_name, safe_stderr_print

# A century of hours is already "all recent context"; anything larger is a
# caller bug (or nan/inf/bool garbage) and must fail as ValueError, not as
# OverflowError/TypeError deep inside timedelta (DA, 2026-12-15).
MAX_HOURS_BACK = 24 * 365 * 100

_MAX_TEXT = 10_000
_MAX_ID = 512
_MAX_SCAN = 10_000
# Rendered context lines and the search query must not carry bidi/control
# spoofing; surrogates must not reach downstream encoders either.
# Private-use (Co) and noncharacter/unassigned (Cn) glyphs render as
# nothing in most fonts, so "fact"+U+E000 beside "fact" is a visually
# identical twin line, and invisible-only content/query attests a
# phantom episode/search. Blank glyphs below have visible categories
# (So/Lo/Mn) but no ink: braille blank, Hangul fillers, Khmer inherent
# vowels, object replacement, combining grapheme joiner.
_INVISIBLE = ("Cc", "Cf", "Cs", "Zl", "Zp", "Cn", "Co")
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so category-C
# refusal missed them; explicit here, not via mixed-script heuristic.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc viramas / musical stems render as nothing (same set as
# core/config, core/verifier): "a1"+virama stood beside "a1" as a
# second recent fact and rode verbatim into the search query.
# Visible Mc vowel signs (e.g. U+093E) are not in this set.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils
# Look-alike letters folded only inside the dedupe key, so a Cyrillic/Greek
# twin of an episode id ("а1" for "a1") collapses into the original
# instead of rendering as a second recent fact. Pure-script ids that do
# not collide with an earlier row are unaffected.
_CONFUSABLE_FOLD = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "к": "k", "м": "m", "н": "h", "в": "b", "т": "t", "і": "i", "ј": "j",
    "ѕ": "s", "һ": "h", "α": "a", "ο": "o", "ρ": "p", "τ": "t", "υ": "u",
    "χ": "x", "κ": "k", "ν": "v", "ε": "e", "ι": "i", "ա": "a", "օ": "o",
})
# Reverse spellings for a Latin letter smuggled into a Cyrillic- or
# Greek-majority word ("пaмять" with Latin a): folding that word to
# Latin would move it away from the honest Cyrillic spelling, so the
# minority letters fold back into the majority script instead. Pure
# words are never folded, so honest "рот" and "pot" stay two facts.
_LATIN_TO_CYRILLIC = str.maketrans({
    "a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "y": "у",
    "x": "х", "k": "к", "m": "м", "h": "н", "b": "в", "t": "т",
    "i": "і", "j": "ј", "s": "ѕ",
})
_LATIN_TO_GREEK = str.maketrans({
    "a": "α", "e": "ε", "o": "ο", "p": "ρ", "t": "τ", "u": "υ",
    "x": "χ", "k": "κ", "v": "ν", "i": "ι",
})
_LATIN_LOWER_RE = re.compile(r"[a-z]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_GREEK_RE = re.compile(r"[\u0370-\u03ff]")
# ASCII Cc glyphs are the only ASCII chars _inert rewrites (to space);
# a translate table does that at C speed instead of a per-char loop.
_ASCII_INERT_TABLE = {cp: " " for cp in range(0x20)}
_ASCII_INERT_TABLE[0x7F] = " "
_SUPPLEMENTARY_RE = re.compile(r"[\U00010000-\U0010ffff]")
# Distinct-glyph flood guard (probed 2026-12-16): a 10k row of 10k
# distinct glyphs made _inert classify every glyph in Python
# (~5-11ms/row, ~0.9s per 100 such rows) and _has_visible scan the
# distinct set. The BMP classes below are DERIVED at import from the
# same registries/categories the per-glyph classifier uses (one BMP
# scan, ~35ms, beside a ~1.5s module import), never re-typed, so
# they cannot drift from the semantics: a BMP-only regex class
# matches through the regex bitmap at C speed (~0.07ms/10k), while
# supplementary glyphs in the class would break the bitmap
# (~8ms/10k measured), so those still classify per distinct glyph,
# through a bounded cache shared across rows. The cache is capped
# and cleared when full: a flood of ever-new glyphs cannot grow it
# without bound, and classification is a pure function of the
# registries, so a cached action is bit-identical to a fresh one.
_KEEP = object()
_GLYPH_ACTION_CACHE: dict = {}
_GLYPH_VISIBLE_CACHE: dict = {}
_GLYPH_CACHE_CAP = 16_384


def _glyph_inert_action(ch: str):
    """_inert rewrite for one glyph: None (drop), " " or _KEEP."""
    if (ch in _MC_VIRAMAS or ch in _FORMAT_MN
            or unicodedata.category(ch) == "Me"
            or "\ufe00" <= ch <= "\ufe0f"
            or "\U000e0100" <= ch <= "\U000e01ef"):
        return None
    if ch in _BLANK_GLYPHS or unicodedata.category(ch) in _INVISIBLE:
        return " "
    return _KEEP


def _glyph_visible(ch: str) -> bool:
    return (ch not in _BLANK_GLYPHS and ch not in _FORMAT_MN
            and (unicodedata.category(ch)[0] in "LN"
                 or unicodedata.category(ch) == "So"))


def _cached(cache: dict, ch: str, classify):
    # Membership, not .get: None is a real inert action (drop).
    if ch in cache:
        return cache[ch]
    action = classify(ch)
    if len(cache) >= _GLYPH_CACHE_CAP:
        cache.clear()
    cache[ch] = action
    return action


def _bmp_class(predicate) -> str:
    """Regex class body of BMP codepoints where predicate(ch) holds."""
    parts = []
    start = None
    for cp in range(0x10001):
        if cp < 0x10000 and predicate(chr(cp)):
            if start is None:
                start = cp
        elif start is not None:
            parts.append(re.escape(chr(start)) if start == cp - 1
                         else re.escape(chr(start)) + "-"
                         + re.escape(chr(cp - 1)))
            start = None
    return "".join(parts)


# BMP glyphs _inert rewrites (drop or space); everything else in the
# BMP is kept verbatim, so the negated anchored class settles a
# BMP-only row in one bitmap scan.
_INERT_CANDIDATE_BMP = _bmp_class(
    lambda ch: _glyph_inert_action(ch) is not _KEEP)
_INERT_CANDIDATE_BMP_RE = re.compile("[" + _INERT_CANDIDATE_BMP + "]")
_INERT_SAFE_BMP_RE = re.compile("[^" + _INERT_CANDIDATE_BMP + r"]*\Z")
# Every BMP glyph _has_visible accepts; a search hit settles it, and
# a miss means only supplementary glyphs can still be visible.
_VISIBLE_BMP_RE = re.compile("[" + _bmp_class(_glyph_visible) + "]")
# Supplementary-flood отсечение (measured 2026-12-16 22:35 CET: warm
# _inert+_has_visible ~5.7ms/10k distinct plane-1 glyphs, ~4.3ms
# plane-2 CJK, ~9.2ms private-use; a regex class carrying
# supplementary ranges falls off the bitmap, ~8.3ms/10k on a clean
# row, so it cannot settle a clean flood). Exact category proof
# instead: a glyph whose category is in _KEEP_CATEGORIES and which
# is not a special glyph (blank/format-Mn/Mc-virama) always keeps
# in _inert, and an L/N/So glyph that is not special is always
# visible while no L/N/So category means nothing is visible --
# verified over all 0x110000 codepoints in the 22:35 probe
# (bad_keep=0, bad_visible=0). map(unicodedata.category) runs in C
# (~0.9ms/10k); the special-glyph check is 49 C substring scans
# (~0.02ms/10k). The proof only runs on supplementary-dense rows
# (prefix sample gate, semantics-free: a sparse prefix or a hostile
# row simply falls back to the per-glyph path, so recall is
# unchanged) and only for exact str (a subclass could lie in
# __iter__ about which glyphs the categories describe).
_KEEP_CATEGORIES = frozenset((
    "Lu", "Ll", "Lt", "Lm", "Lo", "Nd", "Nl", "No",
    "Pc", "Pd", "Ps", "Pe", "Pi", "Pf", "Po",
    "Sm", "Sc", "Sk", "So", "Zs"))
_SPECIAL_GLYPHS = _BLANK_GLYPHS | _FORMAT_MN | _MC_VIRAMAS


def _supplementary_dense(text: str) -> bool:
    return (len(text) >= 1024
            and len(_SUPPLEMENTARY_RE.findall(text[:512])) >= 128)


def _category_keep_all(text: str) -> bool:
    return (type(text) is str
            and not any(ch in text for ch in _SPECIAL_GLYPHS)
            and set(map(unicodedata.category, text)) <= _KEEP_CATEGORIES)


def _category_visible_decision(text: str):
    """True/False when categories prove visibility, else None."""
    if type(text) is not str:
        return None
    categories = set(map(unicodedata.category, text))
    if not any(cat[0] in "LN" or cat == "So" for cat in categories):
        return False
    if not any(ch in text for ch in _SPECIAL_GLYPHS):
        return True
    return None
# Multi-glyph look-alikes (rn/m, cl/d, vv/w) fold ONLY inside the L1
# dedupe skeleton and ONLY in identifier-like tokens (carrying a
# digit, "_" or "-": "admin-1"/"adrnin-1", "password2"/"passvvord2").
# Folding prose would merge honest distinct facts ("burn"/"bum",
# "clear"/"dear", "wave"/"vvave", pure-alpha "admin"/"adrnin" stay
# distinct -- the standing judgement in core.text_utils), and no
# identity/access/erasure key folds them. Residual, fail-closed in
# dedupe only: honest identifier-like twins ("burn2"/"bum2") now
# collapse to one L1 line; widening or narrowing that is Велан's
# judgement call, pinned by tests either way.
_MULTI_GLYPH_FOLD = (("rn", "m"), ("cl", "d"), ("vv", "w"))
_IDENTIFIER_LIKE_RE = re.compile(r"[0-9_-]")


def _fold_multi_glyph_skeleton(token: str) -> str:
    if not ("rn" in token or "cl" in token or "vv" in token):
        return token
    if not _IDENTIFIER_LIKE_RE.search(token):
        return token
    for twin, plain in _MULTI_GLYPH_FOLD:
        token = token.replace(twin, plain)
    return token


def _text_digest(text: str) -> str:
    """Dedupe digest of episode text, homoglyph-twin aware.

    Id dedupe already folds confusables, but the identical-text
    collapse digested only casefolded text, so "fаct" (Cyrillic а),
    fullwidth and small-capital spellings rendered beside the honest
    line as a second recent fact (probed 2026-12-16). NFKC and the
    central seen-lookalike fold state compat/exotic spellings as the
    plain letters they render; a word mixing Latin with Cyrillic or
    Greek folds its minority letters into the majority script. The
    rendered text itself is never altered.
    """
    # is_normalized is a C-speed exact pre-check: when it holds,
    # NFKC is the identity and the normalize pass is skipped
    # (distinct-glyph flood, probed 2026-12-16).
    normalized = (text if unicodedata.is_normalized("NFKC", text)
                  else unicodedata.normalize("NFKC", text))
    folded = fold_seen_lookalikes(normalized.casefold())
    # Fast path, exact: with no Latin a-z, or no Cyrillic/Greek at all
    # (pure ASCII), no word can take a minority-script fold, and
    # split(" ")/join(" ") is the identity, so the digest is over
    # ``folded`` itself -- except the identifier-like multi-glyph
    # skeleton fold, which still needs the per-word pass when a
    # twin spelling is present at all (C-speed substring gate).
    # The per-word Python scan below is only for genuinely
    # mixed-script or multi-glyph-twin text (probed 2026-12-16:
    # hostile-scan speed; minority-fold semantics unchanged).
    if (str.isascii(folded) or not _LATIN_LOWER_RE.search(folded)) and not (
            "rn" in folded or "cl" in folded or "vv" in folded):
        return hashlib.sha256(folded.encode("utf-8")).hexdigest()
    words = []
    for word in folded.split(" "):
        # Regex gates first: a pure-Latin or pure-Cyrillic word can
        # take no minority fold, so per-char counting (the old
        # mixed-script flood cost) runs only on truly mixed words,
        # and there findall counts at C speed.
        cyrillic_present = _CYRILLIC_RE.search(word)
        greek_present = None if cyrillic_present else _GREEK_RE.search(word)
        if (_LATIN_LOWER_RE.search(word)
                and (cyrillic_present or greek_present)):
            latin = len(_LATIN_LOWER_RE.findall(word))
            cyrillic = (len(_CYRILLIC_RE.findall(word))
                        if cyrillic_present else 0)
            if cyrillic > latin:
                word = word.translate(_LATIN_TO_CYRILLIC)
            elif (_GREEK_RE.search(word)
                    and len(_GREEK_RE.findall(word)) > latin):
                word = word.translate(_LATIN_TO_GREEK)
            else:
                word = word.translate(_CONFUSABLE_FOLD)
        words.append(_fold_multi_glyph_skeleton(word))
    return hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()


def _real_isinstance(value, types) -> bool:
    # isinstance() consults a hostile __class__ property, which can
    # raise BaseException (with a secret) verbatim, and a spoofed
    # __class__ attests a type the object does not have, crashing
    # the unbound base-class read. type() never consults __class__;
    # honest subclasses still pass and read via the base class
    # (probed 2026-12-17, HOLES=20/30).
    return issubclass(type(value), types)

def _validate_hours_back(hours_back) -> float:
    # Exact types only: an int/float subclass can lie in __float__ (stored
    # 1e9 reported as 24), and a huge plain int must fail as ValueError,
    # not OverflowError from float().
    if type(hours_back) not in (int, float):
        raise ValueError("hours_back must be a number of hours")
    try:
        hours = float(hours_back)
    except OverflowError:
        raise ValueError("hours_back must be a number of hours") from None
    if not math.isfinite(hours) or not 1 <= hours <= MAX_HOURS_BACK:
        raise ValueError(f"hours_back must be within [1, {MAX_HOURS_BACK}]")
    return hours


def _plain_capped(value, cap: int) -> str | None:
    """Plain-str copy of at most ``cap`` chars, or None for non-strings.

    ``str.__getitem__`` bypasses subclass overrides, so a str subclass
    cannot forge the query or the rendered episode text, and the cap is
    applied before any scanning of a huge string.
    """
    if not _real_isinstance(value, str):
        return None
    return str.__getitem__(value, slice(0, cap))


def _inert(text: str) -> str:
    # Combining twins (Mc viramas, Me enclosing marks, variation
    # selectors) are dropped outright: they attach to the previous
    # glyph, so "факт"+virama is the same readable text as "факт",
    # never a second fact or a different query. Blank/invisible
    # glyphs become a space so words they separated stay separated.
    # Same semantics, C speed (probed 2026-12-16, hostile-scan and
    # distinct-glyph flood): ASCII via a fixed translate table; a
    # BMP row with no candidate glyph returns untouched after one
    # bitmap scan; otherwise only candidate BMP glyphs and distinct
    # supplementary glyphs classify (bounded cache), never every
    # distinct glyph in the row. Hostile glyphs still rewrite
    # exactly as the per-glyph oracle did -- the early exit fires
    # only when the derived class proves none is present.
    if str.isascii(text):
        return str.translate(text, _ASCII_INERT_TABLE)
    if _supplementary_dense(text) and _category_keep_all(text):
        return text
    if _INERT_SAFE_BMP_RE.match(text):
        candidates = set(_SUPPLEMENTARY_RE.findall(text))
        if not candidates:
            return text
    else:
        candidates = set(_INERT_CANDIDATE_BMP_RE.findall(text))
        candidates.update(_SUPPLEMENTARY_RE.findall(text))
    table = {}
    for ch in candidates:
        action = _cached(_GLYPH_ACTION_CACHE, ch, _glyph_inert_action)
        if action is not _KEEP:
            table[ord(ch)] = action
    if not table:
        return text
    return str.translate(text, table)


def _has_visible(text: str) -> bool:
    # Combining marks alone have no base glyph to render on; a line or
    # query of only marks is invisible-only text, not context. A
    # readable base is a letter, number or other-symbol (emoji):
    # punctuation/symbol-only "..." / "$" attested a phantom fact and
    # a phantom search query nobody can read back as content.
    # Derived BMP visible class (bitmap search): a hit settles it,
    # a miss leaves only supplementary glyphs to classify, through
    # the bounded cache -- a distinct-glyph flood of punctuation or
    # marks no longer scans its whole distinct set in Python.
    if _VISIBLE_BMP_RE.search(text):
        return True
    if not _SUPPLEMENTARY_RE.search(text):
        return False
    # Early exit on the first visible supplementary glyph instead
    # of materialising the whole distinct set (flood rows whose
    # first glyph is already visible settle in O(1) Python steps).
    # An invisible supplementary flood (private-use/marks/punct)
    # would scan every distinct glyph in Python (~3.3ms/10k
    # measured); after 64 distinct invisible glyphs on a dense row
    # the exact category proof above decides, and only an
    # inconclusive row (special glyph beside L/N/So) resumes here.
    seen = set()
    category_tried = False
    # Base-class iterator: a str subclass lying in __iter__ must not
    # forge a visible glyph the stored characters do not contain.
    for ch in str.__iter__(text):
        if ord(ch) > 0xFFFF and ch not in seen:
            seen.add(ch)
            if _cached(_GLYPH_VISIBLE_CACHE, ch, _glyph_visible):
                return True
            if (not category_tried and len(seen) >= 64
                    and _supplementary_dense(text)):
                category_tried = True
                decision = _category_visible_decision(text)
                if decision is not None:
                    return decision
    return False


def _episode_text(episode: dict) -> str:
    truncated = False
    for field in ("content", "name"):
        raw = dict.get(episode, field)
        plain = _plain_capped(raw, _MAX_TEXT)
        if plain is None:
            continue
        # Honest truncation: text past the scan cap (e.g. a negation
        # after 10k spaces) must not vanish silently while the short
        # head reads as the complete episode (probed 2026-12-16).
        if str.__len__(raw) > _MAX_TEXT:
            tail = str.__getitem__(raw, slice(_MAX_TEXT, 2 * _MAX_TEXT))
            if tail.strip() or (
                str.__len__(raw) > 2 * _MAX_TEXT and not tail.strip()
            ):
                truncated = True
        collapsed = " ".join(_inert(plain).split())
        if collapsed and _has_visible(collapsed):
            return collapsed + " ..." if truncated else collapsed
        # Invisible-only content is not text; fall through to the name
        # instead of rendering an empty line that crowds out real context.
    return ""


def _allowed_group_ids() -> set:
    """Configured memory group ids; empty when config is unreadable.

    Search already binds each scope to one group, but a row that still
    carries a foreign group_id must not be delivered as recent context
    (same revalidation pattern as knowledge/retrieval). Rows without a
    group_id keep the legacy behaviour: the scoped search vouched for
    them. Group names alone do not separate users sharing one instance;
    that boundary stays with the instance user id.
    """
    try:
        memory = get_config().memory
        groups = (
            memory.personal_group_id,
            memory.project_group_id,
            memory.knowledge_group_id,
            memory.experience_group_id,
        )
    except BaseException:
        # Sync read, no await point: a hostile config property raising
        # KeyboardInterrupt/SystemExit+secret is an unreadable config,
        # not a genuine cancellation (probed 2026-12-17, HOLES=7/11).
        return set()
    return {g for g in groups if type(g) is str and g.strip()}


async def get_l1_context(graphiti, user_context: str, hours_back: int = 24) -> str:
    """Return recent episodic context using the canonical scoped retrieval service."""
    hours = _validate_hours_back(hours_back)
    plain_context = _plain_capped(user_context, _MAX_TEXT)
    if plain_context is None or not _has_visible(_inert(plain_context)):
        raise ValueError("user_context must be a non-empty string")
    query = _inert(plain_context).strip()
    # Honest truncation, mirroring _episode_text: a >10k user_context
    # was silently cut, so a negation in the tail never reached the
    # search while the head read as the whole context. Name it in the
    # rendered partial marker below; a whitespace-only tail is not a
    # truncation of anything searchable.
    incomplete: list = []
    if str.__len__(user_context) > _MAX_TEXT:
        tail = str.__getitem__(user_context, slice(_MAX_TEXT, 2 * _MAX_TEXT))
        if tail.strip() or (
            str.__len__(user_context) > 2 * _MAX_TEXT and not tail.strip()
        ):
            incomplete.append("user context truncated to first "
                              f"{_MAX_TEXT} characters")

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=hours)
    # Small clock-skew allowance; a forged/future timestamp must not
    # permanently dominate "recent" context.
    latest = now + timedelta(minutes=5)
    # Bounded graph budget: L1 is the fast recent-context path, so one
    # slow scope must degrade to partial memory (MemoryOps contract)
    # instead of hanging the answer indefinitely.
    result = await MemoryOps(graphiti, get_instance_user_id()).search_memory(
        query,
        limit=20,
        include_episodes=True,
        include_entities=False,
        timeout_seconds=10.0,
    )

    # Incompleteness must be named in the rendered context: a failed
    # scope, an unreadable/dying episode stream or the scan cap must
    # not read as "searched everything, this is all" (probed
    # 2026-12-16: failed_scopes was ignored entirely, so a timed-out
    # personal scope rendered as a complete recent context, and an
    # empty partial search claimed no recent episodes exist).
    try:
        failed = result.failed_scopes
    except AttributeError:
        failed = None
        # Absent field (legacy duck-typed result) is complete; a
        # property that exists but raises AttributeError from inside
        # is an unreadable status, and reading it as absent rendered
        # a possibly-partial search as complete.
        try:
            present = (
                "failed_scopes" in vars(result)
                or any("failed_scopes" in vars(cls)
                       for cls in type(result).__mro__)
            )
        except BaseException:
            present = True
        if present:
            incomplete.append("search status unreadable")
    except BaseException:
        failed = None
        incomplete.append("search status unreadable")
    if _real_isinstance(failed, (list, tuple)):
        # Base-class length/iterator only: truthiness of a list/tuple
        # subclass consults hostile __bool__ (KeyboardInterrupt+secret
        # escaped verbatim; a lying False hid a failed scope and the
        # partial search rendered complete — probed 2026-12-17,
        # HOLES=7/11). Scan is capped: names show at most 8, so a
        # multi-million row list must not be walked whole.
        is_list = _real_isinstance(failed, list)
        failed_len = list.__len__(failed) if is_list else tuple.__len__(failed)
        names = []
        iterator = list.__iter__(failed) if is_list else tuple.__iter__(failed)
        for _ in range(min(failed_len, 64)):
            item = next(iterator)
            if type(item) is str and item.strip() and len(names) < 8:
                names.append(" ".join(_inert(item[:64]).split()))
        if names:
            incomplete.append("scopes not searched: " + ", ".join(names))
        elif failed_len:
            incomplete.append("some scopes not searched")
    elif failed is not None:
        # Any other present value (truthy or not, hostile __bool__
        # included) is an unreadable status, never completeness;
        # truthiness itself is never consulted.
        incomplete.append("some scopes not searched")
    # SearchResult.truncated (a cap cut rows/text) was ignored, so a
    # truncated search rendered as complete recent context and a
    # truncated empty search claimed no recent episodes exist
    # (probed 2026-12-16, HOLES=4). Exact False is the only complete
    # attestation: True names the cut, any other present value
    # (1, None, a raising property) is an unreadable status, never
    # completeness. An absent field stays legacy-complete, mirroring
    # failed_scopes above.
    try:
        search_truncated = result.truncated
    except AttributeError:
        try:
            present = (
                "truncated" in vars(result)
                or any("truncated" in vars(cls)
                       for cls in type(result).__mro__)
            )
        except BaseException:
            present = True
        if present and "search status unreadable" not in incomplete:
            incomplete.append("search status unreadable")
    except BaseException:
        if "search status unreadable" not in incomplete:
            incomplete.append("search status unreadable")
    else:
        if search_truncated is True:
            incomplete.append(
                "search results truncated, more matches not shown")
        elif search_truncated is not False:
            if "search status unreadable" not in incomplete:
                incomplete.append("search status unreadable")
    try:
        episodes = result.episodes
    except BaseException:
        episodes = []
        incomplete.append("episode list unreadable")
    if episodes is None or _real_isinstance(episodes, (str, bytes, dict)):
        if episodes is not None:
            incomplete.append("episode list unreadable")
        episodes = []

    allowed_groups = _allowed_group_ids()
    # dedupe_key -> (timestamp, text); a later row for the same episode
    # replaces the stored one only when strictly newer, so search order
    # cannot make a stale version win over its correction, while a
    # same-time homoglyph twin still loses to the first row.
    recent_by_key: dict = {}
    # Identical text under different ids is a repeat, not corroboration:
    # it must not crowd the ten context lines as five "recent facts".
    text_keys: dict = {}
    id_aliases: dict = {}
    try:
        # Base-class iterators: a list/tuple/set subclass must not invent
        # episodes that are not in its storage. Plain generators keep the
        # trusted-iterator behaviour (dying mid-stream is handled below).
        if _real_isinstance(episodes, list):
            iterator = list.__iter__(episodes)
        elif _real_isinstance(episodes, tuple):
            iterator = tuple.__iter__(episodes)
        elif _real_isinstance(episodes, (set, frozenset)):
            iterator = type(episodes).__iter__(episodes) if type(episodes) in (set, frozenset) else set.__iter__(episodes)
        else:
            iterator = iter(episodes)
    except BaseException:
        iterator = iter(())
        incomplete.append("episode stream unreadable")
    scanned = 0
    for _ in range(_MAX_SCAN):  # bounded scan of driver rows
        try:
            episode = next(iterator)
        except StopIteration:
            break
        except BaseException:
            # A driver iterator dying mid-stream must not sink the whole
            # context; what was already collected stays honestly usable,
            # but the partial stream must be named, not read as complete.
            incomplete.append("episode stream ended early")
            break
        scanned += 1
        # Exact dict only: a dict subclass could forge uuid/content/
        # created_at through an overridden get().
        if type(episode) is not dict:
            continue
        group_id = dict.get(episode, "group_id")
        if group_id is not None and (
            type(group_id) is not str or group_id not in allowed_groups
        ):
            continue
        timestamp = normalize_dt(dict.get(episode, "created_at"))
        if timestamp is None or not cutoff <= timestamp <= latest:
            continue
        text = _episode_text(episode)
        if not text:
            continue
        ep_id = None
        for field in ("uuid", "id"):
            # Plain capped copy from stored characters: a str subclass
            # lying in __len__/strip() must not smuggle a huge id past
            # the cap or hide a real id behind a blank strip().
            plain = _plain_capped(dict.get(episode, field), _MAX_ID + 1)
            if plain is not None and plain.strip():
                ep_id = plain
                break
        if ep_id is not None:
            # An unbounded id was casefolded/scanned whole and stored in
            # the seen-set: 2000 rows of 100k ids took ~32s. Identity
            # beyond the cap is malformed, not context.
            if len(ep_id) > _MAX_ID:
                continue
            # Padded/case/invisible/whitespace variants are one episode,
            # not two: NBSP-vs-space and variation-selector twins fold
            # into the original instead of rendering as a second fact.
            # NFC in the key: the NFD twin of an NFC uuid ("cafe<0301>"
            # beside "café") rendered as a second recent fact under a
            # visually identical id, while the Cyrillic twin already
            # collapsed through the confusable fold below.
            key = " ".join(
                unicodedata.normalize("NFC", "".join(
                    ch
                    for ch in ep_id.casefold()
                    if ch not in _BLANK_GLYPHS
                    and ch not in _FORMAT_MN
                    and ch not in _MC_VIRAMAS
                    and unicodedata.category(ch) not in _INVISIBLE
                    and unicodedata.category(ch) != "Me"
                    and not "\ufe00" <= ch <= "\ufe0f"
                    and not "\U000e0100" <= ch <= "\U000e01ef"
                )).split()
            )
            if not key or not _has_visible(key):
                continue
            # A mixed-script id (Latin a + Cyrillic а) is a homoglyph
            # twin of a real episode, never a second recent fact.
            if is_mixed_script_identifier(key):
                continue
            # Identifier-like multi-glyph twin ("adrnin-1" beside
            # "admin-1") is one episode, not two; a pure-alpha id
            # ("burn" beside "bum") stays distinct (see
            # _fold_multi_glyph_skeleton).
            dedupe_key = ("id", _fold_multi_glyph_skeleton(
                key.translate(_CONFUSABLE_FOLD)))
        else:
            # No identity: identical repeats are noise, not corroboration.
            digest = _text_digest(text)
            dedupe_key = ("text", digest)
        # Same text under another id joins the first key instead of
        # taking a second line; the newest occurrence wins below.
        # Reuse the no-id digest instead of hashing the text twice.
        text_digest = digest if ep_id is None else _text_digest(text)
        canonical = text_keys.setdefault(text_digest, dedupe_key)
        canonical = id_aliases.get(canonical, canonical)
        text_keys[text_digest] = canonical
        if canonical != dedupe_key:
            # Remember the collapsed id too, so its later correction
            # replaces this line instead of standing beside the stale copy.
            id_aliases.setdefault(dedupe_key, canonical)
        dedupe_key = id_aliases.get(dedupe_key, canonical)
        existing = recent_by_key.get(dedupe_key)
        # Replace only on a meaningful step: duplicate rows of one
        # episode differ by microseconds of clock noise, and that noise
        # must not let a twin displace the first row; a real correction
        # is at least a second newer (or present where the stored row
        # was only clock-skew future).
        if (
            existing is None
            or (timestamp <= now < existing[0])
            or (
                (timestamp <= now) == (existing[0] <= now)
                and timestamp >= existing[0] + timedelta(seconds=1)
            )
        ):
            recent_by_key[dedupe_key] = (timestamp, text)

    if scanned >= _MAX_SCAN:
        # One probe row past the cap: exactly-at-cap is complete, one
        # more row (or a stream dying there) means unseen episodes.
        try:
            next(iterator)
            incomplete.append("more episodes beyond scan limit not examined")
        except StopIteration:
            pass
        except BaseException:
            incomplete.append("episode stream ended early")

    recent = list(recent_by_key.values())

    # Clock-skew allowance admits near-future rows, but they must not
    # outrank genuinely newest episodes: present rows first (newest to
    # oldest), skew-future rows only after them.
    recent.sort(key=lambda item: (item[0] <= now, item[0]), reverse=True)
    label = int(hours) if hours == int(hours) else hours
    lines = [f"📋 L1 Recent Context (last {label}h):", ""]
    if not recent:
        if incomplete:
            lines.append(
                "No recent matching episodes found in the part that "
                "could be searched.")
        else:
            lines.append("No recent matching episodes found.")
    else:
        for timestamp, text in recent[:10]:
            if len(text) > 320:
                text = text[:317] + "..."
            lines.append(f"• {timestamp.isoformat()} — {text}")
        if len(recent) > 10:
            # Silent top-10 reads as "all recent episodes"; name the rest.
            lines.append(f"• … (+{len(recent) - 10} more episodes not shown)")
    if incomplete:
        lines.append(
            "• ⚠️ Partial recent context (" + "; ".join(incomplete) + ")")

    return "\n".join(lines)


async def test_l1():
    graphiti = await get_graphiti_client().ensure_ready()
    print(await get_l1_context(graphiti, "Fractal Memory development", hours_back=48))


if __name__ == "__main__":
    try:
        asyncio.run(test_l1())
    except KeyboardInterrupt:
        # Genuine Ctrl-C and a forged interrupt with a secret-bearing
        # message both end here; the message is never printed.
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
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
