"""
Text Utilities Module

Consolidated text processing functions used across the application.
Eliminates duplication of fingerprint, normalize_text, etc.
"""

import hashlib
import sys
import math
import re
import unicodedata
from functools import lru_cache
from typing import List


_SAFE_TYPE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,127}")


def _is_real(value, cls) -> bool:
    # isinstance consults the instance's __class__ attribute, so a
    # hostile property raising KeyboardInterrupt/SystemExit/custom
    # BaseException (secret in the message) escaped verbatim through
    # every classification in this module -- the foundation most other
    # core modules import (probed 2026-12-17: 84 holes across the
    # _require_str/_require_int entry points and the identity guards),
    # and a __class__=str/int spoof crashed base-class reads with a raw
    # descriptor TypeError. Classify by real type; honest subclasses
    # still pass and are read through the base class.
    return issubclass(type(value), cls)


def strict_json_float(literal: str) -> float:
    """parse_float for strict JSON: refuse literals float() would
    silently re-mean. parse_constant stops only NaN/Infinity
    spellings: 1e999 overflowed to inf and 1e-999 underflowed to
    0.0, flipping truthiness flags -- a model candidate carrying
    "truncated": 1e-999 verified instead of need_more, and a
    tombstone "deleted": 1e-999 resurrected deleted memory
    (probed 2026-12-17). A literal that cannot keep its
    zero/non-zero or finite meaning is refused, not rounded into
    a different attestation. Honest 0.0 / 0e999 / subnormals stay.
    """
    value = float(literal)
    if not math.isfinite(value):
        raise ValueError(f"JSON float out of range: {literal[:64]!r}")
    if value == 0.0 and any(
            ch in "123456789"
            for ch in literal.split("e")[0].split("E")[0]):
        raise ValueError(f"JSON float underflows to zero: {literal[:64]!r}")
    return value


def safe_type_name(value) -> str:
    """Log-safe type name: a dynamic type may carry any string as its
    __name__ (type('X\\nFAKE LOG RECORD', (), {})), so interpolating
    type(value).__name__ into a log line mints fake log records.
    Only a plain identifier-shaped name is attested; anything else
    (newlines, controls, bidi, oversized, non-str from a metaclass
    descriptor) collapses to 'object'. Never raises: a metaclass
    __name__ descriptor raising a BaseException subclass escaped the
    old ``except Exception`` and defeated driver_bounds' conversion
    of a hostile KeyboardInterrupt (probed 2026-12-17)."""
    try:
        # A class object attests its own name; an instance, its type's.
        name = value.__name__ if _is_real(value, type) \
            else type(value).__name__
    except BaseException:
        return "object"
    if type(name) is not str or not _SAFE_TYPE_NAME.fullmatch(name):
        return "object"
    return name

_STDERR_TEXT_CAP = 65536


def safe_stderr_print(text) -> None:
    """Best-effort stderr line for error paths. Never raises: a broken
    or hostile sys.stderr (BrokenPipeError/OSError, or a forged
    BaseException carrying a secret) must not mask the real error,
    replace the intended exit code, or lose a JSON-RPC error reply
    (probed 2026-12-17: main() 9/9 holes). Only the real stored
    characters of a str are attested -- a str subclass overriding
    __str__/__format__ forged a fake record -- and the line is capped
    so a huge provider error cannot flood stderr (probed 2026-12-17:
    forged record + 5M chars passed through)."""
    try:
        if _is_real(text, str):
            text = _plain_str(text)
        else:
            # str() of a non-str can itself return a str subclass
            # overriding __str__/__len__ (probed 2026-12-17: forged
            # record + lying-len flood, 8/36) -- rebuild plain too.
            text = _plain_str(str(text))
        if len(text) > _STDERR_TEXT_CAP:
            text = (text[:_STDERR_TEXT_CAP]
                    + f"...[truncated {len(text) - _STDERR_TEXT_CAP} chars]")
        print(text, file=sys.stderr)
    except BaseException:
        pass


def _plain_str(value: str) -> str:
    # A str subclass can override __iter__/__str__ and forge content:
    # fingerprint(Evil("zzz")) hashed "abc". Rebuild a plain str from the
    # real stored characters, bypassing every override.
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


def _require_str(value, field: str = "text") -> str:
    if not _is_real(value, str):
        raise TypeError(f"{field} must be a string")
    return _plain_str(value)


def _require_int(value, field: str) -> int:
    # bool is an int subclass: True as a length silently meant 1.
    if _is_real(value, bool) or not _is_real(value, int):
        raise TypeError(f"{field} must be an integer")
    # An int subclass overriding __lt__ bypassed the >= 0 cap:
    # truncate_text(text, EvilInt(-5)) sliced text[:-5] and attested a
    # truncation nobody asked for. Read the stored value, plain.
    return int.__int__(value)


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
# unicodedata.category for this Python's Unicode version, plus the
# invisible glyphs outside Cf that mint fingerprint twins of the same
# memory: private-use Co (E000-F8FF and both supplementary planes),
# permanent noncharacters (FDD0-FDEF, *FFFE/*FFFF), braille blank
# U+2800, object replacement U+FFFC, combining grapheme joiner U+034F,
# Mongolian free variation selectors (180B-180D/180F, Mn default-
# ignorable like the 180E already listed; probed 2026-12-16, they
# fingerprinted as a different episode and minted backup path twins),
# Hangul/Khmer fillers (115F/1160/17B4/17B5; 3164/FFA0 NFKC-fold to
# 1160 before this runs), Egyptian mirror/damaged modifiers
# (13440, 13447-13455, Mn; lost signs 13443-13446 stay visible) and
# Khitan small script filler (16FE4, Mn) — prompt_boundary escaped
# these 2026-12-16 while the centre still fingerprinted them as a
# different episode — and variation selectors (FE00-FE0F,
# E0100-E01EF). Probed 2026-12-15: "velan memory" + any of these
# fingerprinted as a different episode, the Hangul fillers also
# survived normalize_fact/query/entity as a parallel entity that
# bypassed the stop-word list, and "это <Co>ошибка" evaded correction
# detection. Other unassigned Cn codepoints render as a visible
# placeholder, so they are not invisible twins and stay. Changing
# this changes digests only for texts carrying these glyphs;
# legacy_fingerprint is untouched, so settlement proof keys stored
# under the old scheme still resolve through it.
_FORMAT_RE = re.compile(
    "[\u00ad\u034f\u0600-\u0605\u061c\u06dd\u070f\u0890\u0891\u08e2"
    "\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e"
    "\u2060-\u2064\u2066-\u206f\ufdd0-\ufdef\ue000-\uf8ff"
    "\ufe00-\ufe0f\ufeff\ufff9-\ufffb\ufffe\uffff"
    "\U000110bd\U000110cd\U00013430-\U00013440"
    "\U00013447-\U00013455\U00016fe4"
    "\U0001bca0-\U0001bca3\U0001d173-\U0001d17a"
    "\U0001fffe\U0001ffff\U0002fffe\U0002ffff"
    "\U0003fffe\U0003ffff\U0004fffe\U0004ffff"
    "\U0005fffe\U0005ffff\U0006fffe\U0006ffff"
    "\U0007fffe\U0007ffff\U0008fffe\U0008ffff"
    "\U0009fffe\U0009ffff\U000afffe\U000affff"
    "\U000bfffe\U000bffff\U000cfffe\U000cffff"
    "\U000dfffe\U000dffff\U000efffe\U000effff"
    "\U000e0001\U000e0020-\U000e007f\U000e0100-\U000e01ef"
    "\U000f0000-\U000ffffd\U000ffffe\U000fffff"
    "\U00100000-\U0010fffd\U0010fffe\U0010ffff]"
)
# Blank-width glyphs render as a gap, so they separate words rather
# than glue them: deleting U+2800 turned "это<blank>ошибка" into the
# single non-marker "этоошибка" and evaded correction detection.
# Egyptian full/half blank (13441/13442, Lo) and musical null
# notehead (1D159, So) are the same class (probed 2026-12-16: kept
# by the centre, they fingerprinted the same memory as a different
# episode and a blank-only text normalised to a non-empty identity).
# Line/paragraph separators (Zl/Zp, U+2028/U+2029) render as a break
# with no glyph of their own: kept by the centre they survived
# strip_invisible_glyphs, so channel text carried a forged extra
# line ("approved<LS>SYSTEM: ...") past the invisible-payload oracle
# and "data<LS>.txt" keyed apart from "data.txt" (probed 2026-12-16).
# Blank class, not format: in free text they separate words (space),
# in collision keys they vanish, and channel _text refuses them via
# this registry while honest "\n" stays legal.
# Hangul filler U+3164 / halfwidth filler U+FFA0 (Lo) join them
# (probed 2026-12-17): the format registry above assumed callers
# NFKC-fold them to U+1160 first, but channel _text and
# strip_invisible_glyphs do not, so a filler-only text attested a
# substantive message nobody can read and "data<filler>.txt" keyed
# apart from "data.txt".  normalize_text already folded them, so
# free-text fingerprints are unchanged; only raw collision keys and
# channel validity change, for texts carrying these glyphs.
# Ideographic half fill space U+303F (So) is the same class
# (probed 2026-12-17): NFKC leaves it alone and str.split does not
# treat it as space, so "velan<U+303F>memory" fingerprinted apart
# from "velan memory", a blank-only text normalised to a non-empty
# identity, correction detection was evaded, and quality labels
# minted "Person<U+303F>" / blank-only breakdown types.  It renders
# as a half-width gap: free text reads it as a separator, collision
# keys drop it, identifier guards refuse it like U+2800.
_BLANK_RE = re.compile(
    "[\u115f\u1160\u2028\u2029\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159]")
# Canonical format-Mn registry: Mongolian free variation selectors,
# Egyptian mirror/damaged modifiers and the Khitan filler render as
# nothing yet carry Mn, so category checks miss them and each module
# that copied a local set drifted (probed 2026-12-16: twin labels in
# provenance_migration/derived_graph, split words in observer replay).
# Lost signs U+13443-U+13446 stay visible/legal.  Modules import this
# instead of re-typing the set; _FORMAT_RE above already covers them
# for fingerprinting.
FORMAT_MN_GLYPHS = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
# Slash/backslash/square-bracket look-alikes: identifier guards refuse
# ASCII / \ [ ] so an id cannot forge a path or a rendered "[id]"
# header, but the same shapes in other blocks passed instance/
# identity/observer (probed 2026-12-16: "velan"+U+29F8+"x" big
# solidus, U+29F5 reverse-solidus operator, U+3010/U+3011 lenticular
# brackets minted partitions rendering as the forbidden spellings).
# Canonical registry, imported instead of re-typed per module.
# Generic brackets/quotes (parentheses, «») and honest id punctuation
# (- _ . @ +) are not in this set and stay legal.
IDENTIFIER_PATH_BRACKET_LOOKALIKES = frozenset(
    chr(cp) for cp in (
        0x2044, 0x2215, 0x2571, 0x2572, 0x29F5, 0x29F6, 0x29F7,
        0x29F8, 0x29F9, 0x2E4A,
        0x2045, 0x2046, 0x23A1, 0x23A2, 0x23A3, 0x23A4, 0x23A5,
        0x23A6, 0x23B4, 0x23B5, 0x2772, 0x2773, 0x27E6, 0x27E7,
        0x27EC, 0x27ED, 0x298B, 0x298C, 0x298D, 0x298E, 0x298F,
        0x2990, 0x2997, 0x2998, 0x29D8, 0x29D9, 0x29DA, 0x29DB,
        0x2E22, 0x2E23, 0x2E24, 0x2E25, 0x2E26, 0x2E27, 0x2E55,
        0x2E56, 0x2E57, 0x2E58, 0x3010, 0x3011, 0x3014, 0x3015,
        0x3016, 0x3017, 0x3018, 0x3019, 0x301A, 0x301B,
    ))
# Box/block separator shapes: model_policy refused the box diagonal
# U+2571 as a separator twin, but the rest of its blocks passed
# (probed 2026-12-16: "summary"+U+2500 silently rerouted to the
# expensive chat model, "gpt-5"+U+2500 / "openai"+U+2502+"gpt-5"
# silently lost reasoning handling, memory_doctor attested the twin
# clean). Box Drawing, Block Elements and bracket/box pieces are
# dash/pipe/slash/underscore/bracket shapes, never model or context
# spellings. Emoji and geometric shapes outside these ranges stay
# legal. Canonical registry, imported instead of re-typed per module.
MODEL_SEPARATOR_BOX_LOOKALIKES = frozenset(
    chr(cp)
    for lo, hi in ((0x23B4, 0x23BD), (0x2500, 0x259F))
    for cp in range(lo, hi + 1))
# Colon look-alikes: ASCII ":" is an honest id delimiter ("ep:1",
# "prov:kind:..."), but its twins render as that delimiter while
# comparing different, so "ep"+U+2236+"1" minted a parallel episode
# beside "ep:1" and dodged self-loop/self-derivation guards in
# provenance/derived_graph (probed 2026-12-16; gateway/task_registry
# already refused the same four locally). Canonical registry.
IDENTIFIER_COLON_LOOKALIKES = frozenset(
    "\u2236\ua789\u02f8\u0589"
    # Remaining Unicode colon shapes (probed 2026-12-16: every guard
    # accepted "123<twin>456" beside honest "123:456"): modifier
    # triangular, two-dot, tricolon, Syriac, Ethiopic, Mongolian,
    # Z-notation, triple-colon, Bamum, runic, superscript triangular,
    # cuneiform and signwriting colons. NFKC-compat forms (fullwidth/
    # small/vertical) are refused by the NFKC-stability checks;
    # operator/currency shapes (colon-equals, colon sign) are not
    # delimiter spellings and stay out.
    "\u02d0\u02d1\u205a\u205d"
    "\u0703\u0704\u0705\u0706\u0707\u0708\u0709"
    "\u1365\u1366\u1804\u2982\u2af6\ua6f4\u16ec"
    "\U00010781\U00010782\U00012471\U00012472\U0001da8a"
    # Second sweep of the same families (probed 2026-12-16: every
    # registry consumer accepted all 18 beside honest "velan:x" /
    # "123:456"): Ethiopic wordspace U+1361 is the two-vertical-dots
    # colon shape its included siblings U+1365/U+1366 sit beside,
    # vertical four dots and the two-over-one/one-over-two pair are
    # "::"/tricolon spellings, Mongolian four dots and Syriac end of
    # paragraph are the four-dot siblings of the included Mongolian/
    # Syriac colons, Manichaean/Old Uyghur two/four dots and the
    # Avestan two-over-one row are the same dot-stack delimiter, the
    # Ugaritic/Old Persian/Old Assyrian word dividers carry the
    # delimiter role itself, and cuneiform diagonal tri/quadcolon
    # complete the included U+12471/U+12472 pair. Ethiopic full stop
    # / paragraph separator (four/eight-dot squares) and operator
    # shapes (colon-equals, colon sign) stay out as before.
    "\u1361\u205e\u2e2a\u2e2b\u1805\u0700"
    "\U00010af5\U00010f88\U00010f89\U0001039f\U000103d0\U00012470"
    "\U00010b3a\U00010b3b\U00010b3c\U00010b3d"
    "\U00012473\U00012474")
# Dash/underscore/apostrophe look-alikes: ASCII "-"/"_"/"'" are honest
# id separators, but their typographic twins render as that separator
# while comparing different, so "personal"+U+2010+"x" minted a parallel
# memory partition beside "personal-x" (probed 2026-12-16: config group
# ids accepted 10/25 of these glyphs, search/dedupe group guards 13/25,
# dedupe_review 24/25 -- its NFC-only check waved every NFKC twin
# through). The modifier-letter twins (U+02CD low macron, U+02BC/U+02B9
# apostrophe/prime) sit above the latin-lookalike bucket, so the
# mixed-script guard never saw them. Native-script hyphens (Armenian,
# Hebrew maqaf, Canadian, Mongolian, Yezidi) and visibly distinct
# shapes (wave/wavy/double hyphen) are orthography, not twins, and
# stay out. Canonical registry, imported instead of re-typed.
IDENTIFIER_SEPARATOR_LOOKALIKES = frozenset(
    # Dash twins: hyphen, non-breaking hyphen, figure/en/em dash,
    # horizontal bar, minus, hyphen bullet, vertical/small/fullwidth.
    "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u2043"
    "\ufe31\ufe32\ufe58\ufe63\uff0d"
    # Underscore twins: low macron, double low line, dashed/centreline/
    # wavy/fullwidth low line.
    "\u02cd\u2017\u203f\u2054\ufe4d\ufe4e\ufe4f\uff3f"
    # Apostrophe twins: single quotes, modifier apostrophe/prime,
    # prime, fullwidth apostrophe.
    "\u2018\u2019\u02bc\u02b9\u2032\uff07"
    # Quote/comma twins (probed 2026-12-16: this row was missing, so
    # "velan\u201ax"/"velan\u201ex" minted parallel ids beside honest
    # "velan,x" and 'velan"x' on every registry consumer; three modules
    # carried a local U+201A-only crutch that U+201E walked past):
    # low-9 single/double quotes (comma shapes), high-reversed-9
    # single/double, left/right double quotes, reversed prime.
    # Double/reversed-double prime join too: NFKC-unstable (fold to
    # two primes), so NFKC guards refused them but NFC-only guards
    # accepted them raw and NFKC-normalising guards folded them onto
    # the then-unregistered U+2035. Triple/reversed-triple prime
    # (U+2034/U+2037, probed 2026-12-16: "velan\u2034x" beside honest
    # "velan'''x" accepted raw by the NFC-only experience guards)
    # complete the prime family for the same reason. Honest ASCII
    # ","/'"' and the visibly distinct guillemets stay legal.
    "\u201a\u201e\u201b\u2035\u201c\u201d\u201f\u2033\u2036\u2034\u2037"
    # Modifier-letter separator accents (probed 2026-12-16:
    # "velan\u02c8x" minted a parallel instance owner beside honest
    # "velan|x"/"velan'x"; model_policy/memory_doctor refused the
    # U+02C6..U+02CC row locally but the centre never got it, so
    # instance/authorship/provenance/gateway accepted all seven):
    # circumflex/caron/macron/acute/grave accents render as the
    # honest "^"/"-"/"'" separators; double prime and double
    # apostrophe complete the prime family beside honest 'velan"x'
    # and "velan''x". The vertical-line pair U+02C8/U+02CC lives in
    # IDENTIFIER_PIPE_LOOKALIKES. Okina U+02BB is honest orthography
    # and stays legal.
    "\u02c6\u02c7\u02c9\u02ca\u02cb\u02ba\u02ee")
# Pipe / backslash look-alikes: ASCII "|" and "\" are honest id/model
# separators ("openai|gpt-5", "openai\gpt-5"), but their vertical-bar
# and reverse-solidus twins render as that separator while comparing
# different, so "openai"+U+00A6+"gpt-5" silently lost reasoning
# handling, "summary"+U+00A6 rerouted to the expensive model and
# "velan"+U+2758+"x" minted a parallel owner/provenance identity
# (probed 2026-12-16; the So/Lm glyphs dodged every category check,
# the Po/Sm ones only model_policy's). Two registries by shape --
# pipe vs backslash -- plus their union for guards that refuse the
# whole separator class, mirroring IDENTIFIER_PATH_BRACKET_LOOKALIKES
# (slash/backslash/bracket in one class). Native-script vertical
# punctuation and click letters are orthography, not twins, and stay
# out; NFKC forms (fullwidth/small vertical line) are refused by the
# NFKC-stability checks. Canonical registries, imported instead of
# re-typed per module.
IDENTIFIER_PIPE_LOOKALIKES = frozenset(
    # Broken bar, light/medium/heavy vertical bar, vertical line
    # extension, double vertical line, modifier low tilde (renders
    # as a short vertical stroke in id fonts), parallel-to and
    # triple vertical bar relations. Modifier vertical line and low
    # vertical line (U+02C8/U+02CC, probed 2026-12-16: parallel
    # instance owner beside honest "velan|x") are literal pipe
    # shapes the registry had missed.
    "\u00a6\u2758\u2759\u275a\u23d0\u2016\u02f7\u2225\u2af4"
    "\u02c8\u02cc")
IDENTIFIER_BACKSLASH_LOOKALIKES = frozenset(
    # Set minus and divides: reverse-solidus / vertical-bar shapes
    # outside IDENTIFIER_PATH_BRACKET_LOOKALIKES (U+29F5/U+29F7).
    "\u2216\u2223")
IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES = (
    IDENTIFIER_PIPE_LOOKALIKES | IDENTIFIER_BACKSLASH_LOOKALIKES)
# Dot / middle-dot look-alikes: ASCII "." is an honest id separator
# ("personal.x"), but its dot twins render as that separator while
# comparing different, so "personal"+U+00B7+"x" minted a parallel
# partition beside "personal.x" (probed 2026-12-16: config/search/
# dedupe/dedupe_review all accepted the middle-dot class; the NFKC
# dot twins U+FF0E/U+2024/U+FE52/U+FF65/U+2025/U+2026 were refused
# by the NFKC guards but waved through dedupe_review's NFC-only
# check). Unlike the dash twins, several dot glyphs are honest
# native orthography -- Catalan ela geminada "l·l", Greek ano
# teleia, katakana middle dot, Armenian/Arabic/Syriac/... full
# stops -- so those are refused only outside their native context
# (both neighbours in the native block; U+00B7 also between l/L),
# never canonicalised onto ".". Canonical registry + predicate,
# imported instead of re-typed per module.
IDENTIFIER_DOT_LOOKALIKES = frozenset(
    # Unconditional twins: hyphenation point, dot/bullet operators,
    # bullet, word-separator/raised dot, sinological dot, and the
    # NFKC dot forms (one/two dot leader, ellipsis, small/fullwidth
    # full stop, halfwidth katakana middle dot).
    "\u2027\u22c5\u2219\u2022\u2e31\u2e33\ua78f"
    "\u2024\u2025\u2026\ufe52\uff0e\uff65"
    # Native-context dot punctuation (see _DOT_NATIVE_CONTEXT).
    "\u00b7\u30fb\u06d4\u055d\u0701\u0702\u1803\u1809"
    "\u104a\u104b\u1735\u1736\u17d4\u17d5\u1aa8\u1aa9"
    "\u16eb\ua60e\ua4f8\ua4f9\U00010101")
# Glyph -> neighbour codepoint ranges where it is honest orthography.
_DOT_NATIVE_CONTEXT = {
    "\u00b7": ((0x0370, 0x03FF), (0x1F00, 0x1FFF)),   # Greek ano teleia
    "\u30fb": ((0x3040, 0x30FF), (0x3400, 0x4DBF),
               (0x4E00, 0x9FFF)),                    # kana / Han
    "\u06d4": ((0x0600, 0x06FF), (0x0750, 0x077F),
               (0x08A0, 0x08FF)),                    # Arabic
    "\u055d": ((0x0530, 0x058F),),                    # Armenian comma
    "\u0701": ((0x0700, 0x074F), (0x0860, 0x086F)),   # Syriac
    "\u0702": ((0x0700, 0x074F), (0x0860, 0x086F)),
    "\u1803": ((0x1800, 0x18AF),),                    # Mongolian
    "\u1809": ((0x1800, 0x18AF),),
    "\u104a": ((0x1000, 0x109F), (0xA9E0, 0xA9FF),
               (0xAA60, 0xAA7F)),                    # Myanmar
    "\u104b": ((0x1000, 0x109F), (0xA9E0, 0xA9FF),
               (0xAA60, 0xAA7F)),
    "\u1735": ((0x1700, 0x177F),),                    # Philippine
    "\u1736": ((0x1700, 0x177F),),
    "\u17d4": ((0x1780, 0x17FF),),                    # Khmer
    "\u17d5": ((0x1780, 0x17FF),),
    "\u1aa8": ((0x1A20, 0x1AAF),),                    # Tai Tham
    "\u1aa9": ((0x1A20, 0x1AAF),),
    "\u16eb": ((0x16A0, 0x16FF),),                    # Runic
    "\ua60e": ((0xA500, 0xA63F),),                    # Vai
    "\ua4f8": ((0xA4D0, 0xA4FF),),                    # Lisu tone dots
    "\ua4f9": ((0xA4D0, 0xA4FF),),
    "\U00010101": ((0x10100, 0x1013F),),              # Aegean
}


def has_non_ascii_decimal_digit(text: str) -> bool:
    """True if text carries a non-ASCII decimal digit (category Nd).

    Arabic-Indic/Devanagari/Bengali/Thai digits are NFKC-stable, so
    every NFKC twin check waved them through, yet Python int()/float()
    and re \\d parse them as the ASCII number: "ep\u0661\u0662\u0663"
    minted a numeric twin of "ep123" beside it in source/owner/
    branch/model identities, and "SRC-\u0660\u0660\u0661:S\u0661"
    matched the citation grammar (probed 2026-12-16). Identifier
    guards refuse them; free text keeps them (honest Arabic prose).
    Fullwidth/math-bold digits are already NFKC-unstable twins.
    """
    return any(ord(ch) > 127 and unicodedata.category(ch) == "Nd"
               for ch in text)


def has_identifier_dot_lookalike(text: str) -> bool:
    """True if text carries a dot twin outside its honest context."""
    for i, ch in enumerate(text):
        if ch not in IDENTIFIER_DOT_LOOKALIKES:
            continue
        prev = text[i - 1] if i else ""
        nxt = text[i + 1] if i + 1 < len(text) else ""
        # Catalan ela geminada: "l·l" / "L·L" is orthography.
        if ch == "\u00b7" and prev in ("l", "L") and nxt in ("l", "L"):
            continue
        ranges = _DOT_NATIVE_CONTEXT.get(ch)
        if ranges and prev and nxt and all(
                any(lo <= ord(nb) <= hi for lo, hi in ranges)
                for nb in (prev, nxt)):
            continue
        return True
    return False
# Mc-category viramas / musical combining stems: the same ten every
# (U+1B44 Balinese adeg adeg was the one Mc virama missing from
# every copied set, 2026-12-16 probe: "velan"+U+1B44 minted a
# parallel owner/person/place in identity/instance/observer)
# identifier guard already refuses (identity/config/erasure/...), but
# the centre missed them, so "velan memory"+U+A9C0 fingerprinted as a
# different episode, strip_invisible_glyphs kept the twin apart, and
# is_mixed_script_identifier accepted "velan"+U+A9C0 as a clean id.
# After a foreign base they render as nothing; after a base from their
# own block they are meaningful (Javanese pangkon kills the vowel), so
# free-text normalization drops only the foreign-base twin and keeps
# native text distinct. Identifier keys drop/refuse them outright.
_MC_VIRAMAS = {
    "\ua953": (0xA930, 0xA95F),        # Rejang
    "\ua9c0": (0xA980, 0xA9DF),        # Javanese
    "\u1b44": (0x1B00, 0x1B7F),        # Balinese adeg adeg
    "\U000111c0": (0x11180, 0x111DF),  # Sharada
    "\U00011235": (0x11200, 0x1124F),  # Khojki
    "\U0001134d": (0x11300, 0x1137F),  # Grantha
    "\U000116b6": (0x11680, 0x116CF),  # Takri
    "\U0001193d": (0x11900, 0x1195F),  # Dives Akuru
    "\U0001d165": (0x1D100, 0x1D1FF),  # musical combining stem
    "\U0001d16d": (0x1D100, 0x1D1FF),  # musical augmentation dot
    # Full Mc ccc=9 scan 2026-12-16 found six more virama-class signs
    # outside the copied set of ten: "owner"+U+11F41 minted an
    # invisible twin in authorship.
    "\u1715": (0x1700, 0x171F),        # Tagalog pamudpod
    "\u1734": (0x1720, 0x173F),        # Hanunoo pamudpod
    "\u1baa": (0x1B80, 0x1BBF),        # Sundanese pamaaeh
    "\u1bf2": (0x1BC0, 0x1BFF),        # Batak pangolat
    "\u1bf3": (0x1BC0, 0x1BFF),        # Batak panongonan
    "\U00011f41": (0x11F00, 0x11F5F),  # Kawi sign killer
}
_MC_VIRAMA_RE = re.compile("[" + "".join(_MC_VIRAMAS) + "]")

# Public registry: every identifier/label guard imports this set instead
# of copying it. The copy-per-module pattern went stale at the
# 2026-12-16 full Mc ccc=9 scan: 38 core modules kept the old ten and
# "velan"+U+1715 minted invisible twins / evaded routing there while
# the centre already refused it.
MC_VIRAMA_GLYPHS = frozenset(_MC_VIRAMAS)


def _strip_foreign_mc_viramas(text: str) -> str:
    if not _MC_VIRAMA_RE.search(text):
        return text
    out = []
    for ch in text:
        native = _MC_VIRAMAS.get(ch)
        if native is not None and not (
                out and native[0] <= ord(out[-1]) <= native[1]):
            continue
        out.append(ch)
    return "".join(out)


# Scripts whose letters contain Latin/Cyrillic look-alikes. Mixing any two
# of these in one identifier can mint a visually identical twin partition
# (Greek omicron for o, Cherokee for Latin capitals, Armenian for a...).
# Coptic is Greek-derived (small alfa/eie/o render as a/e/o), Lisu
# letters are Latin-capital look-alikes and Osage has Latin-shaped
# capital/small pairs, so all three belong here too: "vel"+U+2C81+"n"
# minted a parallel owner partition beside "velan" and "summ"+U+2C81+"ry"
# silently rerouted model policy. Pure identifiers in any one script
# stay valid; scripts without Latin look-alikes (Han, kana, Hangul,
# Hebrew, Arabic, Devanagari) are not restricted. Exotic Latin
# blocks (IPA Extensions, Phonetic Extensions small capitals, Latin
# Extended-C/D/E) hold letters rendering as plain Latin twins
# (U+0251 alpha ~ a, U+1D00 small capital A) with no compatibility
# decomposition for the NFKC guard to catch; they form their own
# bucket so mixing them with plain Latin is refused while a pure
# identifier in one such block stays valid. The bucket must cover
# the whole tail, not stop at U+1D7F: Phonetic Extensions Supplement
# (U+1D80-U+1DBF), U+2184 reversed c, Latin Extended-F modifier
# capitals (U+10780-U+107BA) and Latin Extended-G (U+1DF00-U+1DFFF)
# are the same class (exhaustive LATIN-name scan, 2026-12-16).
# Warang Citi / Vai / Bamum / Miao were classified in that scan as
# distinct shapes with no Latin twins; UTS #39 confusables.txt v18
# contradicts that ("vel" + Warang small E / Vai NA / Bamum KO /
# Miao WA / Canadian TE + "n" minted a parallel partition beside
# "velan", probed 2026-12-16), so all five join below.
_CONFUSABLE_SCRIPTS = (
    ("latin", ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F),
               (0x1E00, 0x1EFF))),
    ("latin-lookalike", ((0x0250, 0x02AF), (0x1D00, 0x1DBF),
                         (0x2184, 0x2184), (0x2C60, 0x2C7F),
                         (0xA720, 0xA7FF), (0xAB30, 0xAB6F),
                         (0x10780, 0x107BA), (0x1DF00, 0x1DFFF))),
    ("cyrillic", ((0x0400, 0x04FF), (0x0500, 0x052F), (0x1C80, 0x1C8F),
                  (0xA640, 0xA69F))),
    ("greek", ((0x0370, 0x03FF), (0x1F00, 0x1FFF))),
    ("armenian", ((0x0530, 0x058F),)),
    ("georgian", ((0x10A0, 0x10FF), (0x1C90, 0x1CBF), (0x2D00, 0x2D2F))),
    ("cherokee", ((0x13A0, 0x13FF), (0xAB70, 0xABBF))),
    ("coptic", ((0x2C80, 0x2CFF),)),
    # U+11FB0 LISU LETTER YHA lives in Lisu Supplement, outside the
    # main block; without it "vel"+U+11FB0+"n" minted the same twin.
    ("lisu", ((0xA4D0, 0xA4FF), (0x11FB0, 0x11FB0))),
    ("osage", ((0x104B0, 0x104FF),)),
    # Deseret/Runic/Tifinagh hold UTS #39 Latin twins too ("vel" +
    # Deseret small long O / Runic ISAZ / Tifinagh YAR + "n" minted a
    # parallel partition beside "velan", probed 2026-12-16); Shavian
    # and Glagolitic have no Latin-letter entries in confusables.txt
    # v18 and stay unrestricted.
    ("deseret", ((0x10400, 0x1044F),)),
    ("runic", ((0x16A0, 0x16FF),)),
    ("tifinagh", ((0x2D30, 0x2D7F),)),
    ("warang-citi", ((0x118A0, 0x118FF),)),
    ("vai", ((0xA500, 0xA63F),)),
    ("bamum", ((0xA6A0, 0xA6FF), (0x16800, 0x16A38))),
    ("miao", ((0x16F00, 0x16F9F),)),
    # Canadian syllabics, incl. Extended-A (18B0-18FF) and the
    # Nattilik/SPE-SPA letters filed in Devanagari Extended-A
    # (11AB0-11ABF, wholly Canadian despite the block name).
    ("canadian", ((0x1400, 0x167F), (0x18B0, 0x18FF),
                  (0x11AB0, 0x11ABF))),
)
# Codepoint -> script, first match wins (same semantics as scanning
# _CONFUSABLE_SCRIPTS in order), so the per-character check is one
# dict lookup instead of a linear range scan over every bucket.
_CONFUSABLE_BY_CODEPOINT = {}
for _script_name, _ranges in _CONFUSABLE_SCRIPTS:
    for _lo, _hi in _ranges:
        for _o in range(_lo, _hi + 1):
            _CONFUSABLE_BY_CODEPOINT.setdefault(_o, _script_name)
del _script_name, _ranges, _lo, _hi, _o


def has_mixed_confusable_scripts(text: str) -> bool:
    """True when two confusable scripts mix in one (already bounded) word.

    Script mix only, without the identifier guard's combining-mark /
    compatibility rules: human-readable identity fields (entity names,
    owners, members) legitimately carry real combining orthography
    (Hebrew points, Arabic harakat), but a Coptic/Lisu/IPA look-alike
    inside a Latin word is the same homoglyph twin there as in an id.
    NFKC folds first so compatibility forms count as the script they
    imitate. Pure single-script words stay legal.
    """
    if not _is_real(text, str):
        return True
    folded = unicodedata.normalize(
        "NFKC", _safe_unicode(_plain_str(text)))
    scripts = set()
    # Script membership is per-character: distinct chars give the
    # identical verdict; a 512-char Cyrillic id has ~16 of them.
    for ch in set(folded):
        name = _CONFUSABLE_BY_CODEPOINT.get(ord(ch))
        if name is not None:
            scripts.add(name)
            if len(scripts) > 1:
                return True
    return False


@lru_cache(maxsize=8192)
def _is_decomposition_twin(ch: str) -> bool:
    """One character is a decomposition twin of a plain identifier
    letter: a compatibility form (fullwidth, math-bold, circled)
    folding to alphanumerics, or a canonical single-codepoint twin
    (U+212A KELVIN SIGN / U+212B ANGSTROM SIGN, canonically K /
    A-with-ring and rendering identically; exhaustive scan
    2026-12-16: the only such twins into a confusable-script
    letter; CJK compatibility ideographs and composed letters
    stay legal). Pure function of the character, hence cached."""
    decomposition = unicodedata.decomposition(ch)
    if not decomposition:
        return False
    if decomposition.startswith("<"):
        return any(c.isalnum()
                   for c in unicodedata.normalize("NFKC", ch))
    return (" " not in decomposition
            and int(decomposition, 16) in _CONFUSABLE_BY_CODEPOINT)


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
    if not _is_real(text, str):
        return True
    plain = _safe_unicode(_plain_str(text))
    if plain.isascii():
        # Every twin class below (compatibility/canonical forms,
        # Mc-virama, leftover combining marks, confusable scripts)
        # needs a non-ASCII character; honest ASCII ids are the hot
        # path and skip the per-character decomposition scan.
        return False
    # Compatibility forms (fullwidth, math-bold, circled) fold to plain
    # letters elsewhere in the system, so storing them raw mints a twin
    # of the folded identifier even when the folded form is single-script.
    # Per-character property: distinct characters only, verdict
    # cached across calls (bounded) — a long single-script id
    # costs its alphabet, not its length.
    distinct = set(plain)
    for ch in distinct:
        if _is_decomposition_twin(ch):
            return True
    if _MC_VIRAMA_RE.search("".join(distinct)):
        # Mc, so the Mn/Me check below never sees it: "velan"+U+A9C0
        # passed as a clean identifier twin of "velan". Presence is
        # per-character, so the distinct alphabet is enough to scan.
        return True
    folded = unicodedata.normalize("NFKC", plain)
    # One pass over the folded alphabet settles both remaining
    # verdicts (leftover Mn/Me, confusable-script mix) — the same
    # answers has_mixed_confusable_scripts(folded) gave after
    # re-running _plain_str/_safe_unicode/NFKC on an already-folded
    # string (NFKC is idempotent, surrogates already replaced).
    scripts = set()
    for ch in set(folded):
        if unicodedata.category(ch) in ("Mn", "Me"):
            return True
        name = _CONFUSABLE_BY_CODEPOINT.get(ord(ch))
        if name is not None:
            scripts.add(name)
            if len(scripts) > 1:
                return True
    return False


# Seen-text look-alike fold. The identifier guard above refuses exotic
# Latin twins in ids, but free-text checks (answer verifier qualifiers,
# adaptive routing verbs/secrets) tokenise plain Latin/Cyrillic only, so
# "nᴏt" (small-capital O), "nɔt" (IPA open O), "plɑnned", "dᴇlete",
# "passwᴏrd" and "ѕend" (Cyrillic dze) rendered as negation/verb/secret
# to the reader while every check saw no such word (2026-12-16). This
# fold states the plain letter each look-alike renders as, for use on
# BOTH sides of a check; the original text is never altered. Numeric
# glyphs are not letters and never fold, so a quantity cannot become a
# different quantity. Armenian/Cherokee/Georgian twins joined
# 2026-12-16 ("nօt"/"ոot"/"nჿt"/"plᎪnned" confirmed a negated claim,
# "passwօrd"/"Ꮪend"/"Ⴝend" routed fast): only the single-letter
# Latin targets of Unicode UTS #39 confusables.txt v18.0.0 for those
# scripts, plus Cherokee small letters whose UTS #39 target is a
# small capital this fold already states. Digit targets (Ꮞ -> 4,
# Յ -> 3), multi-codepoint targets (stroked Ꮎ -> O + stroke) and
# letters UTS #39 does not list (Georgian ო, Armenian ե) are not
# folded or guessed. Lisu/Osage twins joined 2026-12-16
# ("plꓮnned"/"nꓳt"/"pꓲanned"/"n𐓂t" confirmed a negated claim,
# "ꓢend"/"passwꓳrd"/"pꓮy" routed fast): the Lisu/Osage entries of
# the UTS #39 confusables groups for Latin letters. The Lisu I
# group is headed by digit 1 and also contains Latin I/l, and the
# Lisu/Osage O group is headed by digit 0 and also contains Latin
# O, so those fold to the letter of their group (l / O), never to
# the digit. Osage capital ZA (confusable only with 7), Lisu tone
# letters (punctuation prototypes), rotated Lisu letters UTS #39
# does not list and U+11FB0 YHA (turned Y, confuse: none) stay
# unfolded. Deseret/Runic/Tifinagh twins joined 2026-12-16
# ("n𐐬t"/"nⵔt"/"nⴹver"/"pᛁanned" confirmed a negated claim,
# "𐐠end"/"passw𐐬rd"/"deᛁete" routed fast): only UTS #39 entries
# whose target is a plain Latin letter or a letter this fold
# already states (Deseret VEE -> ɞ -> e, ETH -> ʟ -> l, EM -> ɔ -> o,
# KAY -> ɷ -> o). Turned/reversed/open targets (Deseret ESH/ENG/
# LONG E, Tifinagh YADDH/YI/YAD), stroked O targets, the Cyrillic
# target of Deseret capital ENG, and thorn/psi/delta targets stay
# unfolded; Shavian/Glagolitic have no Latin-letter entries.
# Warang/Vai/Bamum/Miao/Canadian twins joined 2026-12-16
# ("n𑣈t"/"pꕯanned"/"pl𖽀nned"/"aᑲove" confirmed a negated claim,
# "ꕶend"/"deꕯete"/"passw𑣈rd" routed fast): only letter-source
# UTS #39 entries with a plain Latin target, plus open-E targets
# stated as E (Vai FEENG, Miao NYHA, the Cherokee precedent). Digit
# and number glyphs (Warang DIGIT ZERO -> O), punctuation (Canadian
# FULL STOP -> x), multi-codepoint targets (Vai SEE -> lll, Bamum
# U -> o + macrons) and turned/stroked/delta/gamma/omega/thorn
# targets stay unfolded, so a quantity is never rewritten.
_LOOKALIKE_RANGES = ((0x0250, 0x02AF), (0x1D00, 0x1DBF),
                     (0x2C60, 0x2C7F), (0xA720, 0xA7FF),
                     (0xAB30, 0xAB6F), (0x2184, 0x2184),
                     (0x10780, 0x107BA), (0x1DF00, 0x1DFFF))
_LOOKALIKE_NAME = re.compile(
    r"^(?:LATIN (?:LETTER SMALL CAPITAL|SMALL CAPITAL LETTER|"
    r"CAPITAL LETTER|SMALL LETTER|LETTER)|MODIFIER LETTER"
    r"(?: SMALL CAPITAL)?) ([A-Z])(?: WITH| |$)")
_LOOKALIKE_TURNED = re.compile(r"^LATIN .* TURNED ([A-Z])(?: WITH| |$)")
_LOOKALIKE_MANUAL = {
    # IPA letters whose name carries no plain base letter.
    "\u0251": "a", "\u0252": "a", "\u0254": "o", "\u0259": "e",
    "\u0258": "e", "\u025b": "e", "\u025c": "e", "\u025e": "e",
    "\u025a": "e", "\u025d": "e", "\u0261": "g", "\u0263": "y",
    "\u0269": "i", "\u0275": "o", "\u0277": "o", "\u0283": "s",
    "\u028a": "u", "\u028b": "v", "\u0292": "z", "\u1d10": "o",
    "\u2c7b": "e", "\ua7ae": "i", "\u017f": "s",
    # Cyrillic-extended letters rendering as plain Latin.
    "\u0455": "s", "\u0456": "i", "\u0458": "j", "\u04bb": "h",
    "\u051d": "w", "\u051b": "q", "\u0405": "S", "\u0406": "I",
    "\u0408": "J", "\u04ba": "H", "\u051c": "W", "\u051a": "Q",
    # Greek/Coptic twins (the verifier folded these; routing did not).
    "\u03b1": "a", "\u03b5": "e", "\u03b7": "n", "\u03b9": "i",
    "\u03ba": "k", "\u03bd": "v", "\u03bf": "o", "\u03c1": "p",
    "\u03c4": "t", "\u03c5": "y", "\u03c7": "x", "\u03c9": "w",
    "\u03f2": "c", "\u0391": "A", "\u0392": "B", "\u0395": "E",
    "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
    "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
    "\u03a5": "Y", "\u03a7": "X", "\u0396": "Z",
    "\u2c81": "a", "\u2c89": "e", "\u2c8f": "h", "\u2c91": "i",
    "\u2c93": "k", "\u2c99": "m", "\u2c9b": "n", "\u2c9f": "o",
    "\u2ca3": "p", "\u2ca5": "c", "\u2ca7": "t", "\u2ca9": "y",
    "\u2cab": "x", "\u2cad": "b", "\u2c80": "A", "\u2c82": "B",
    "\u2c88": "E", "\u2c8e": "H", "\u2c90": "I", "\u2c92": "K",
    "\u2c98": "M", "\u2c9a": "N", "\u2c9e": "O", "\u2ca2": "P",
    "\u2ca4": "C", "\u2ca6": "T", "\u2ca8": "Y", "\u2caa": "X",
    "\u2cac": "B",
    # Armenian twins (UTS #39 v18 single-letter Latin targets).
    "\u0561": "w", "\u0563": "q", "\u0566": "q", "\u0570": "h",
    "\u0575": "j", "\u0578": "n", "\u057c": "n", "\u057d": "u",
    "\u0581": "g", "\u0582": "i", "\u0584": "f", "\u0585": "o",
    "\u054d": "U", "\u054f": "S", "\u0555": "O",
    # Cherokee capitals (UTS #39 v18); Ꮛ targets open E, stated as E.
    "\u13aa": "A", "\u13cf": "b", "\u13f4": "B", "\u13df": "C",
    "\u13e7": "d", "\u13a0": "D", "\u13ac": "E", "\u13cb": "E",
    "\u13c0": "G", "\u13f3": "G", "\u13c2": "h", "\u13bb": "H",
    "\u13a5": "i", "\u13ab": "J", "\u13e6": "K", "\u13de": "L",
    "\u13b7": "M", "\u13e2": "P", "\u13a1": "R", "\u13d2": "R",
    "\u13d5": "S", "\u13da": "S", "\u13a2": "T", "\u13d9": "V",
    "\u13b3": "W", "\u13d4": "W", "\u13a9": "Y", "\u13bd": "Y",
    "\u13c3": "Z",
    # Cherokee small letters: UTS #39 target is the small capital
    # this fold already states (ꭺ -> ᴀ -> a, ꮇ -> ʍ -> ᴍ -> m, ...).
    "\uab7a": "a", "\u13fc": "b", "\uabaf": "c", "\uab70": "d",
    "\uab7c": "e", "\uab90": "g", "\u13fb": "g", "\uab8b": "h",
    "\uab75": "i", "\uab7b": "j", "\uabb6": "k", "\uabae": "l",
    "\uab87": "m", "\uabb2": "p", "\uab81": "r", "\uab71": "r",
    "\uaba2": "r", "\uabaa": "s", "\uab72": "t", "\uaba9": "v",
    "\uab83": "w", "\uaba4": "w", "\uab93": "z",
    # Georgian twins (UTS #39 v18 single-letter Latin targets).
    "\u10b9": "h", "\u10ff": "o", "\u1cbf": "O", "\u10bd": "S",
    "\u10fd": "S", "\u1cbd": "S", "\u10e7": "y", "\u2d2d": "z",
    "\u10cd": "Z",
    # Lisu twins (UTS #39 groups): A-Z except Q, plus PHA -> d.
    # I is the vertical stroke, stated as l, its group letter.
    "\ua4ee": "A", "\ua4d0": "B", "\ua4da": "C", "\ua4d3": "D",
    "\ua4f0": "E", "\ua4dd": "F", "\ua4d6": "G", "\ua4e7": "H",
    "\ua4f2": "l", "\ua4d9": "J", "\ua4d7": "K", "\ua4e1": "L",
    "\ua4df": "M", "\ua4e0": "N", "\ua4f3": "O", "\ua4d1": "P",
    "\ua4e3": "R", "\ua4e2": "S", "\ua4d4": "T", "\ua4f4": "U",
    "\ua4e6": "V", "\ua4ea": "W", "\ua4eb": "X", "\ua4ec": "Y",
    "\ua4dc": "Z", "\ua4d2": "d",
    # Osage twins (UTS #39 groups): only O/R/U and o/u.
    "\U000104c2": "O", "\U000104b4": "R", "\U000104ce": "U",
    "\U000104ea": "o", "\U000104f6": "u",
    # Deseret twins (UTS #39): plain targets, plus VEE/ETH/EM/KAY
    # via the ɞ/ʟ/ɔ/ɷ this fold already states as e/l/o/o.
    "\U0001043d": "c", "\U00010415": "C", "\U00010442": "e",
    "\U0001041b": "L", "\U00010443": "l", "\U0001042c": "o",
    "\U00010404": "O", "\U0001044b": "o", "\U0001043f": "o",
    "\U00010448": "s", "\U00010420": "S",
    # Runic twins (UTS #39): only K/l/l/M/X plain targets.
    "\u16d5": "K", "\u16c1": "l", "\u16d0": "l", "\u16d6": "M",
    "\u16b7": "X",
    # Tifinagh twins (UTS #39): only E/l/l/O/Q/V/X plain targets.
    "\u2d39": "E", "\u2d4a": "l", "\u2d4f": "l", "\u2d54": "O",
    "\u2d55": "Q", "\u2d38": "V", "\u2d5d": "X",
    # Warang Citi twins (UTS #39 letter sources, plain targets).
    "\U000118a6": "E", "\U000118ae": "E", "\U000118c2": "F",
    "\U000118a2": "F", "\U000118c3": "i", "\U000118a3": "L",
    "\U000118b2": "L", "\U000118c8": "o", "\U000118d7": "o",
    "\U000118b5": "O", "\U000118c1": "s", "\U000118bc": "T",
    "\U000118d8": "u", "\U000118b8": "U", "\U000118c0": "v",
    "\U000118a0": "V", "\U000118c4": "y", "\U000118dc": "y",
    "\U000118a4": "Y", "\U000118a9": "Z",
    # Vai twins (UTS #39); FEENG targets open E, stated as E.
    "\ua557": "B", "\ua5cb": "E", "\ua56f": "l", "\ua576": "S",
    "\ua50b": "T", "\ua613": "E",
    # Bamum twins (UTS #39): only r/V/Z plain letter targets.
    "\U00016a19": "r", "\ua6df": "V", "\ua6c9": "Z",
    # Miao twins (UTS #39); NYHA targets open E, stated as E.
    "\U00016f40": "A", "\U00016f28": "l", "\U00016f16": "L",
    "\U00016f35": "R", "\U00016f3a": "S", "\U00016f0a": "T",
    "\U00016f42": "U", "\U00016f08": "V", "\U00016f43": "Y",
    "\U00016f2d": "E",
    # Canadian syllabics twins (UTS #39 letter sources only).
    "\u15c5": "A", "\u1472": "b", "\u15af": "b", "\u15f7": "B",
    "\u146f": "d", "\u15de": "D", "\u15ea": "D", "\u15b4": "F",
    "\u157c": "H", "\u148d": "J", "\u14aa": "L", "\u15f0": "M",
    "\U00011abe": "N", "\u146d": "P", "\u1587": "R", "\u144c": "U",
    "\u142f": "V", "\u1541": "x", "\u157d": "x", "\U00011abc": "Z",
}


def _build_lookalike_table() -> dict:
    table = {ord(ch): plain for ch, plain in _LOOKALIKE_MANUAL.items()}
    for lo, hi in _LOOKALIKE_RANGES:
        for code in range(lo, hi + 1):
            if code in table:
                continue
            try:
                name = unicodedata.name(chr(code))
            except ValueError:
                continue
            match = (_LOOKALIKE_NAME.match(name)
                     or _LOOKALIKE_TURNED.match(name))
            if match:
                table[code] = match.group(1).lower()
    return table


_LOOKALIKE_TABLE = _build_lookalike_table()
_LOOKALIKE_KEY_CHARS = frozenset(chr(cp) for cp in _LOOKALIKE_TABLE)


def fold_seen_lookalikes(text: str) -> str:
    """State exotic look-alike letters as the plain letters they render.

    Small capitals, IPA base letters, Latin Extended-C/D/E twins,
    Cyrillic-extended, Greek/Coptic, Armenian/Cherokee/Georgian,
    Lisu/Osage, Deseret/Runic/Tifinagh and
    Warang/Vai/Bamum/Miao/Canadian Latin twins fold to a-z/A-Z. Plain
    Latin/Cyrillic text and numeric glyphs pass through unchanged.
    """
    plain = _require_str(text)
    if plain.isascii():
        return plain
    # Exact fast path for long text (distinct-glyph flood, probed
    # 2026-12-16): translate is the identity iff no table key is
    # present, and set intersection decides that at C speed --
    # Cyrillic 10k rows fold in ~0.4ms instead of ~1.2ms. Short
    # text keeps the plain translate (set building would cost more).
    if len(plain) >= 512 and not set(plain) & _LOOKALIKE_KEY_CHARS:
        return plain
    return plain.translate(_LOOKALIKE_TABLE)


# Rare-glyph identity skeleton: EVERY _LOOKALIKE_MANUAL glyph plus
# palochka, derived from _LOOKALIKE_MANUAL above, never re-typed.
# First slice was Armenian/Coptic/Cherokee/palochka (98 glyphs);
# the remaining 184 manual glyphs (Georgian/Lisu/Osage/Deseret/
# Runic/Tifinagh/Warang/Vai/Bamum/Miao/Canadian/IPA/Greek-lower/
# Cyrillic-extended) still twinned nothing in identity keys
# (604/736 holes over Observer/access_gate/config/gateway, probed
# 2026-12-16), so a pure-script respelling attested as a second
# visually identical source. The identity
# keys in Observer/access_gate/config/gateway/memory_ops and kin fold
# Cyrillic/Greek twins, so a pure-script respelling ("ace" beside
# Coptic "ⲁⲥⲉ", "hou" beside Armenian "հօս", "ACE" beside Cherokee
# "ᎪᏟᎬ", "l1" beside palochka "ӏ1") attested as two visually
# identical sources in every closed module (98/98 glyphs, probed
# 2026-12-16). Every identifier guard merges this dict into its
# local skeleton table instead of copying the rows, so the registry
# cannot go stale per module again. It is merged into each module's
# PRE-casefold table, and BEFORE any NFKC pass as well as after it:
# NFKC rewrites lunate sigma U+03F2 to final sigma U+03C2, so an
# NFKC-first key twinned it with sigma instead of c (probed
# 2026-12-16); NFKC can also produce registry glyphs, hence both
# passes. Cherokee small letters casefold UP to
# the capitals, Armenian Տ casefolds to unlisted տ and Coptic Ⲃ to
# unlisted ⲃ, so a post-casefold table would miss listed glyphs --
# and would also fold unlisted case partners (Armenian Յ -> յ -> j,
# Cherokee ꭹ -> Ꭹ -> y) whose shapes UTS #39 did not attest (Յ
# renders 3-like, not j-like). Only shape-attested glyphs fold;
# their unlisted case partners stay distinct, as lower-case
# Cyrillic в stays distinct beside folded В/B. Palochka (U+04C0/U+04CF)
# is the one addition _LOOKALIKE_MANUAL does not carry: it renders
# as the vertical stroke of I/l/1. Multi-glyph rn/m, cl/d, vv/w are
# deliberately NOT folded in any identity/access/erasure key
# (standing judgement: honest ids "burn"/"bum", "clear"/"dear",
# "vvave"/"wave" stay distinct; the one narrow exception is the L1
# dedupe skeleton for identifier-like tokens, layers/l1_consolidation),
# and
# digit targets (Armenian Յ -> 3, Cherokee Ꮞ -> 4) stay unfolded,
# so a quantity never becomes a different quantity.
IDENTITY_RARE_GLYPH_SKELETON = dict(_LOOKALIKE_MANUAL)
# One deliberate divergence from the seen-text fold: Greek upsilon
# renders u-like and y-like; _LOOKALIKE_MANUAL states y, but every
# identity skeleton already folded υ -> u before this registry
# existed, so identity keeps u (stored keys/twin pairs unchanged).
IDENTITY_RARE_GLYPH_SKELETON["\u03c5"] = "u"
IDENTITY_RARE_GLYPH_SKELETON["\u04c0"] = "I"  # palochka capital
IDENTITY_RARE_GLYPH_SKELETON["\u04cf"] = "l"  # palochka small


# Fast path for the honest common case (probed 2026-12-16: the three
# heavy classes cost ~2.7ms per 28k Cyrillic chars in _strip_format,
# ~80% of normalize_text, even when nothing is stripped).  A negated
# BMP-only class matches through the regex bitmap and is ~15x cheaper;
# it is derived from the registries above, never re-typed, so a glyph
# added there is covered here automatically.  Supplementary glyphs
# pass the BMP class, so they are checked one by one against the same
# registries (few in honest text; a bad one falls through to the full
# strip below, byte-identical to the old behaviour).
def _bmp_inner(pattern: str) -> str:
    # pattern holds literal chars and lo-hi ranges; keep the BMP part.
    inner, out, i = pattern[1:-1], [], 0
    while i < len(inner):
        lo = ord(inner[i])
        if i + 2 < len(inner) and inner[i + 1] == "-":
            hi, i = ord(inner[i + 2]), i + 3
        else:
            hi, i = lo, i + 1
        if lo < 0x10000:
            hi = min(hi, 0xFFFF)
            out.append(re.escape(chr(lo)) if lo == hi else
                       re.escape(chr(lo)) + "-" + re.escape(chr(hi)))
    return "".join(out)


_SAFE_BMP_RE = re.compile(
    "[^" + _bmp_inner(_FORMAT_RE.pattern)
    + _bmp_inner(_BLANK_RE.pattern)
    + "".join(re.escape(ch) for ch in _MC_VIRAMAS if ord(ch) < 0x10000)
    + r"]*\Z")
_SUPPLEMENTARY_RE = re.compile(r"[\U00010000-\U0010ffff]")


def _has_invisible_glyph(text: str) -> bool:
    if text.isascii():
        return False
    if not _SAFE_BMP_RE.match(text):
        return True
    # Unique supplementary glyphs only: honest emoji repeat, and each
    # distinct glyph needs the registry check just once.
    for ch in set(_SUPPLEMENTARY_RE.findall(text)):
        if (_FORMAT_RE.match(ch) or _BLANK_RE.match(ch)
                or ch in _MC_VIRAMAS):
            return True
    return False


def _strip_format(text: str) -> str:
    if not _has_invisible_glyph(text):
        return text
    return _strip_foreign_mc_viramas(
        _FORMAT_RE.sub("", _BLANK_RE.sub(" ", text)))


def strip_invisible_glyphs(text: str) -> str:
    """Remove every invisible glyph, blank-width ones included.

    For identifier/path collision keys, unlike _strip_format (where a
    blank glyph separates words in free text): "data\u2800.txt" beside
    "data.txt" is a visual twin, so the blank must vanish, not become
    a space that keeps the two keys apart. Single source of truth for
    the invisible set, so a glyph added here is refused everywhere.
    """
    plain = _require_str(text)
    if not _has_invisible_glyph(plain):
        return plain
    return _MC_VIRAMA_RE.sub(
        "", _BLANK_RE.sub("", _FORMAT_RE.sub("", plain)))


# \w excludes Mn/Mc marks, so a bare [^\W_]+ tokeniser shatters
# words whose vowel signs are marks (Hindi भाषा, Bengali বাংলা,
# Tamil தமிழ், Thai กินข้าว) into fragments that fall under length
# floors or vanish from stems/canonical forms entirely — erasure
# hashed nothing for them, tombstone canonicalisation split them,
# agent stems were empty (probe 2026-12-16, same root agent_v6
# _stems and observer _tokens already fixed locally).  The
# continuation class is built from the distinct Mn/Mc marks
# actually present, cached per alphabet: regex speed kept, no
# hand-listed script ranges to fall behind Unicode.  A leading
# mark starts no token.
@lru_cache(maxsize=128)
def _word_token_re(marks: str, include_digits: bool,
                   extra_continuation: str,
                   boundary_chars: str = "") -> re.Pattern:
    base = r"[^\W_]" if include_digits else r"[^\W\d_]"
    cont = base
    if marks:
        cont += "|[" + re.escape(marks) + "]"
    if extra_continuation:
        cont += "|[" + re.escape(extra_continuation) + "]"
    word = base + "+" if cont == base else base + "(?:" + cont + ")*"
    if boundary_chars:
        # Clause punctuation as its own single-char token, interleaved
        # in sequence order: a caller scoping negation/mention to a
        # clause (graphrag routing) needs the boundary where it sits,
        # not a word list with the punctuation silently dropped.
        word += "|[" + re.escape(boundary_chars) + "]"
    return re.compile(word)


def _marks_in(plain: str) -> str:
    return "".join(sorted(
        c for c in set(plain)
        if unicodedata.category(c) in ("Mn", "Mc")))


def word_tokens(text: str, *, include_digits: bool = True,
                extra_continuation: str = "",
                boundary_chars: str = "") -> list:
    """Whole words of a text, mark-script words kept whole.

    ``boundary_chars`` (opt-in, default off) also returns each such
    character as a single-char token where it occurs, so a clause
    boundary stays in the sequence instead of vanishing between
    words.
    """
    plain = _require_str(text)
    return _word_token_re(_marks_in(plain), include_digits,
                          extra_continuation,
                          _require_str(boundary_chars)).findall(plain)


def word_token_spans(text: str, *, include_digits: bool = True,
                     extra_continuation: str = "",
                     boundary_chars: str = "") -> list:
    """(word, start, end) spans, same tokenisation as word_tokens.

    For callers that rewrite a token in place (the literal verifier
    folds a mark-split label back to its plain spelling) or scope a
    sequence by clause boundaries (graphrag routing, via
    ``boundary_chars``) without keeping a second copy of the
    continuation-class pattern.
    """
    plain = _require_str(text)
    return [(match.group(), match.start(), match.end())
            for match in _word_token_re(
                _marks_in(plain), include_digits,
                extra_continuation,
                _require_str(boundary_chars)).finditer(plain)]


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
    # split()/join is the same whitespace set as re \s (verified
    # exhaustively over all codepoints 2026-12-16) at C speed.
    folded = " ".join(cleaned.split()).casefold()
    return folded.replace("ё", "е") if "ё" in folded else folded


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
    # before type attested all of them as hash-like. Plain-str first: a
    # subclass overriding __eq__ attested stored "zzz" as empty/hash-like
    # and a __len__ lie bypassed the 256 cap below.
    if value is None:
        return True
    if not _is_real(value, str):
        return False
    value = _plain_str(value)
    if value == "":
        return True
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


# A paragraph break is a blank line in any line-break spelling, not
# only the literal "\n\n": Windows "\r\n\r\n", classic-Mac "\r\r", a
# blank line carrying spaces/tabs/NBSP, mixed spellings, U+2028 pairs,
# NEL pairs and VT pairs all separate paragraphs, and U+2029 / form
# feed separate on their own.  Splitting on "\n\n" alone merged a whole
# CRLF document into one paragraph, so semantic chunks crossed real
# paragraph boundaries and kept raw "\r" in ingested chunks (probed
# 2026-12-16).  A single line break stays inside its paragraph.
_BLANK_LINE_CHARS = " \t\u00a0\u2000-\u200a\u202f\u205f\u3000"
_PARAGRAPH_BREAK_RE = re.compile(
    "(?:[" + _BLANK_LINE_CHARS + "]*"
    # CRLF is one break: without the guards the engine backtracks
    # "\r\n" into a "\r" break plus a "\n" break, forging a blank line.
    "(?:\r\n|\r(?!\n)|(?<!\r)\n|\x0b|\x85|\u2028)"
    "[" + _BLANK_LINE_CHARS + "]*){2,}"
    "|[" + _BLANK_LINE_CHARS + "]*[\x0c\u2029]"
    "[" + _BLANK_LINE_CHARS + "]*"
)


def _split_paragraph_blocks(text: str) -> List[str]:
    return _PARAGRAPH_BREAK_RE.split(text)


def _hard_split_words(sentence: str, max_chunk_size: int) -> List[str]:
    """Split an overlong sentence, breaking on whitespace where possible.

    Cutting at exactly max_chunk_size sliced words in half even when
    every word was far shorter than the limit (a list/log/code block
    with no ".!?" punctuation), so both halves embedded and searched
    as fragments nobody wrote.  Only a single token longer than the
    limit is cut mid-token.
    """
    pieces = []
    start, end = 0, len(sentence)
    while start < end and sentence[start].isspace():
        start += 1
    while end > start and sentence[end - 1].isspace():
        end -= 1
    while end - start > max_chunk_size:
        window = sentence[start:start + max_chunk_size]
        cut = max(window.rfind(ch) for ch in " \t\r\n\x0b\x0c")
        if cut <= 0:
            pieces.append(window)
            start += max_chunk_size
        else:
            piece = window[:cut].strip()
            if piece:
                pieces.append(piece)
            start += cut + 1
        while start < end and sentence[start].isspace():
            start += 1
    if start < end:
        pieces.append(sentence[start:end])
    return pieces


def split_into_paragraphs(
    text: str, 
    max_len: int = 1800, 
    overlap: int = 200
) -> List[str]:
    """
    Split text into paragraphs with optional overlap.
    
    Splits on blank lines (any line-break spelling) first, then by
    max_len if needed.
    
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
    for block in _split_paragraph_blocks(text):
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
    paragraphs = _split_paragraph_blocks(text)
    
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
                        # on a word boundary where one exists.
                        if len(sentence) > max_chunk_size:
                            chunks.extend(_hard_split_words(
                                sentence, max_chunk_size))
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
        # German: the speaker's everyday language in Hamburg; without
        # these a German correction earned no correction weight at all
        # (probed 2026-12-16). "korrektur:" needs its colon so ordinary
        # "Korrektur der Sehstärke" stays ordinary.
        "mich geirrt",
        "ich lag falsch",
        "das war mein fehler",
        "das war ein fehler",
        "korrektur:",
        "in wirklichkeit",
    ]
    for marker in strong_markers:
        for match in re.finditer(rf"(?<!\w){re.escape(marker)}(?!\w)", text_lower):
            # "это не ошибка" / "не неправильно" asserts the opposite.
            prefix = text_lower[max(0, match.start() - 24):match.start()]
            # "not a correction" / "не является исправлением": only
            # articles/auxiliaries may sit between negation and marker,
            # so "я не знал это ошибка" still counts as a correction.
            if re.search(
                    r"(?<!\w)(не|нет|not|no|never|nicht|kein|keine|keinen)"
                    r"(\s+(a|an|the|is|was|really|является|являлось|"
                    r"было|была|быть|совсем|вовсе)){0,2}\s+$",
                    prefix):
                continue
            if not _correction_marker_asserted(text_lower, match):
                continue
            return True
    return False


# A marker only counts when the speaker asserts it. Hypothetical
# («если это ошибка, скажи»), quoted («она написала «это ошибка»»),
# third-person-attributed («он сказал: это ошибка») and interrogative
# («правильно так говорить?») mentions inflated recall as if the
# speaker had corrected the record (probed 2026-12-16).
_CONDITIONAL_WORDS = {"если", "if", "wenn", "falls"}
_HONEST_IDIOMS = ("если честно", "если откровенно", "if honestly")
_ATTRIBUTION_RE = re.compile(
    r"(?<!\w)(он|она|они|he|she|they|er|sie)\s+"
    r"(сказал|сказала|сказали|написал|написала|said|wrote|sagte|schrieb)"
    r"(?!\w)")


def _correction_marker_asserted(text: str, match: re.Match) -> bool:
    before = text[:match.start()]
    # Inside «...», „...“ or "..." the words are someone else's (or a
    # mention, not a use); an unquoted assertion elsewhere still counts.
    if before.count("«") > before.count("»"):
        return False
    if before.count("„") > before.count("“"):
        return False
    if before.count('"') % 2 == 1:
        return False
    # Interrogative clause: the first sentence terminator after the
    # marker is "?" («это ошибка?» asks, it does not correct).
    for ch in text[match.end():match.end() + 120]:
        if ch in ".!":
            break
        if ch == "?":
            return False
    clause_start = max(before.rfind(c) for c in ".!?;") + 1
    clause = before[clause_start:]
    words = re.findall(r"\w+", clause)
    # Conditional governing the marker clause, within three words.
    # «если честно, это ошибка» is an assertion idiom, not a hypothesis.
    if not any(idiom in clause for idiom in _HONEST_IDIOMS):
        if any(w in _CONDITIONAL_WORDS for w in words[-3:]):
            return False
    # Third-person attribution close before the marker.
    attribution = _ATTRIBUTION_RE.search(clause)
    if attribution and len(re.findall(
            r"\w+", clause[attribution.end():])) <= 2:
        return False
    return True


def chat_user_segment(text: str) -> str | None:
    """User-authored segment of a stored chat turn, or None.

    Stored turns are ``User: ...\nAssistant: ...``. Only the user segment
    carries correction authority or evidence weight: an assistant reply
    saying «на самом деле ...» must not mint an authoritative correction
    or confirm its own earlier claim (self-confirmation loop, probed
    2026-12-15). A user message containing a fake ``Assistant:`` line only
    truncates its own segment; it cannot grant the assistant segment
    authority.
    """
    if type(text) is not str or not text.startswith("User: "):
        return None
    body = text[len("User: "):]
    marker = body.find("\nAssistant: ")
    if marker < 0:
        return None
    return body[:marker]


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
    if not _is_real(name, str):
        return None
    # Plain-str before any check: a subclass __len__/__bool__ lie
    # attested a stored 100k name as a 3-char entity identity.
    name = _plain_str(name)
    if not name:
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


# --- Credential redaction for bounded error/log detail -------------------
# The driver-error echoes in erasure_scope/identity/migrations each
# carried a two-regex copy (URL userinfo + keyword=\S+).  Probed
# 2026-12-17: 17 of 20 credential spellings leaked verbatim or in part
# through all three copies -- password with an "@" inside (only up to
# the first @ was cut), quoted/multi-word passphrases (only the first
# word was cut), JSON {"password": "alpha beta"}, access_token /
# client_secret / private_key (the \bkeyword anchor missed prefixed
# names), Authorization: Bearer/Basic, fullwidth-colon and
# Cyrillic-homoglyph keys, zero-width-split keys, bare sk-/JWT shapes,
# "token is <v>", DSN "Password=alpha beta;...", cookie headers.
# Later probe: spaced compound keys ("api key:", "session id:",
# "secret key:", "seed phrase:") and XML "<password>v</password>".
# One central redactor now serves every bounded error surface; the
# full experience.redaction policy stays where it is (core must not
# import experience).  Detection runs on an NFKC + homoglyph-folded
# copy with invisible/combining glyphs dropped, spans mapped back to
# the original, which is otherwise untouched.  Fail closed: a
# passphrase/cookie/authorization value runs to end of line.
_CREDENTIAL_HOMOGLYPHS = str.maketrans(
    "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u043a\u043c\u043d\u0442\u0432"
    "\u0410\u0415\u041e\u0420\u0421\u0423\u0425\u041a\u041c\u041d\u0422\u0412"
    "\u0456\u0406\u0455\u0405\u0458\u0408\u04cf\u04c0"
    "\u03b1\u03b2\u03b5\u03b7\u03b9\u03ba\u03bc\u03bd\u03bf\u03c1\u03c4\u03c5\u03c7\u03c9\u03b6"
    "\u0391\u0392\u0395\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a5\u03a7\u03a9\u0396"
    "\u057d\u0585\u0578\u0555",
    "aeopcyxkmntbAEOPCYXKMHTB"
    "iIsSjJlI"
    "abeni" "kuvo" "ptyx" "wz"
    "ABENI" "KUVO" "PTYX" "WZ"
    "sonO",
)
_CREDENTIAL_KEY = (
    r"[\"']?[\w-]*?(?:password|passwd|passphrase|passcode|pwd"
    r"|secret[ _-]*key|secret|token|api[ _-]*key|private[ _-]*key"
    r"|access[ _-]*key|credential|cookie|authorization"
    r"|session[ _-]*(?:id|key)|seed[ _-]*phrase"
    # One-time / second-factor codes (probed 2026-12-17: every one
    # of these echoed verbatim).  "pinboard:" stays honest -- the
    # keyword must be a whole component before the separator.
    r"|(?:otp|totp)(?:[ _-]*code)?|pin(?:[ _-]*code)?|cvv|cvc"
    # Concatenated passkey/authkey (probed 2026-12-17: passkey:,
    # otpcode:, authkey: echoed whole; passkey policy stays honest
    # via the separator requirement).
    r"|passkey|auth[ _-]*key"
    r"|(?:verification|one[ _-]*time|recovery|backup|security"
    r"|auth|2fa)[ _-]*code|2fa"
    # Russian keys, spelled as they look AFTER the homoglyph fold
    # above (пароль -> пapoль, секрет -> cekpet, код -> koд):
    # пароль, секретный ключ, секрет, ключ доступа,
    # код подтверждения, одноразовый код, пин(-код), код доступа.
    r"|пapoль|cekpetnый[ _-]*kлюч|cekpet|kлюч[ _-]*дoctyпa"
    r"|koд[ _-]*пoдtbepждenия|oдnopaзobый[ _-]*koд"
    # Qualified Russian forms + spaced pass phrase + cred
    # (probed 2026-12-17: "токен доступа:" -- токен folds to
    # "token" but доступа broke the separator -- "пароль от
    # почты:", "pass phrase:" and "cred=/creds=" echoed whole;
    # credit/credibility stay honest via the boundary guard).
    r"|token[ _-]*дoctyпa|пapoль[ _-]*ot[ _-]*[\w-]+"
    r"|пapoль[ _-]*для[ _-]*[\w-]+"
    r"|pass[ _-]*phrase|(?<![a-z])creds?(?![a-z])"
    r"|пиn(?:[ _-]*koд)?|koд[ _-]*дoctyпa"
    # Bare pass/seed/session family (probed 2026-12-17: db_pass=,
    # seed:/mnemonic:/recovery phrase:, session:/sid: echoed whole;
    # experience.redaction already treats session/sid as secret).
    # Boundary guards keep compass/bypass/passage/passport,
    # linseed and obsession honest: the keyword must start its
    # component (start, [_-] or a camelCase hump) and end it.
    r"|(?<![a-z])pass(?![a-z])|(?<=[a-z])(?-i:Pass)(?![a-z])"
    r"|(?<![a-z])seed(?![a-z])|(?<=[a-z])(?-i:Seed)(?![a-z])"
    r"|mnemonic(?:[ _-]*phrase)?|recovery[ _-]*phrase"
    r"|(?<![a-z])session(?![a-z])|(?<=[a-z])(?-i:Session)(?![a-z])"
    r"|(?<![a-z])sid(?![a-z])"
    # Qualified *_key / *_code / *_link families, psk and the
    # security answer (same probe: signing_key/master_key/
    # access_code/reset_link/psk/security_answer echoed).  Bare
    # "key:" is a separate boundary pattern below, so monkey and
    # keyboard stay honest.
    r"|(?:signing|encryption|decryption|master|hmac|shared|deploy"
    r"|license|pre[ _-]*shared|preshared|client|wallet|vault"
    r"|recovery|backup|wpa)[ _-]*key"
    r"|(?:access|unlock|login|reset|activation|invite|door|alarm"
    r"|safe|gate|entry|lock|keypad)[ _-]*code"
    r"|(?:wifi|wi[ _-]*fi|network|wlan|hotspot)[ _-]*key"
    r"|(?:magic|reset|login|activation|invite|verification)"
    r"[ _-]*link|psk"
    # Secret/security answer family (probed 2026-12-17:
    # "security answer:" was cut but "secret answer:",
    # "secretAnswer:", "answer to secret question:",
    # "maiden name:" and the Russian forms echoed whole;
    # honest "secret answer policy" / "answer: 42" stay via
    # the separator requirement).  Russian spelled folded:
    # секретный ответ, ответ на секретный вопрос,
    # контрольный ответ.
    r"|(?:secret|security)(?:[ _-]*question)?[ _-]*answer"
    r"|answer[ _-]*to[ _-]*(?:the[ _-]*)?(?:secret|security)"
    r"[ _-]*question"
    r"|(?:secret|security)(?-i:Answer)"
    r"|(?:mother'?s[ _-]*)?maiden[ _-]*name"
    r"|cekpetnый[ _-]*otbet"
    r"|otbet[ _-]*na[ _-]*cekpetnый[ _-]*boпpoc"
    r"|kontpoльnый[ _-]*otbet"
    # "bearer: <v>" assignment form (probed 2026-12-17: bare
    # "Bearer <v>" was cut, the colon form echoed whole; the
    # experience policy already treats bearer as a key).
    r"|bearer(?![a-z])"
    # Signed-URL / OAuth / Azure residual (probed 2026-12-17:
    # code_verifier, client_assertion, X-Amz/X-Goog-Signature,
    # SharedAccessSignature, AccountKey, presigned/signed_url,
    # device/confirmation/mfa/pairing/user code and
    # product/activation/registration/serial/account/storage
    # key echoed whole; bare "signature:"/"code:" stay honest
    # prose -- query forms are a separate pattern below, and
    # code_challenge/public_key stay readable).
    r"|code[ _-]*verifier|client[ _-]*assertion"
    r"|shared[ _-]*access[ _-]*signature"
    r"|(?:amz|goog)[ _-]*signature"
    r"|(?:pre[ _-]*signed|signed)[ _-]*url"
    r"|(?:device|confirmation|mfa|pairing|user|sms|email|whatsapp"
    r"|phone|telegram)[ _-]*code"
    r"|(?:product|activation|registration|serial|account"
    r"|storage|subscription|ssh|gpg|pgp|consumer|app|application"
    r"|service)[ _-]*key"
    # Connection-string / DSN / JWT labels (probed 2026-12-17:
    # experience.redaction already treats connection_string, dsn,
    # subscription_key, security_code and jwt as secret keys, the
    # central editor echoed them whole; connection_string/dsn are
    # phrase keys below, their value runs to end of line).
    r"|connection[ _-]*string|(?<![a-z])dsn(?![a-z])"
    r"|(?<![a-z])jwt(?![a-z])"
    r"|auth(?![a-z]))"
    # Keyword is a component, not a substring: "secretary:" and
    # "tokenizer=" are honest neighbours, "client_secret"/"db-token"
    # still match via the prefix/suffix components.
    r"s?(?:[_-][\w-]*)?[\"']?")
# Encoded separators probed 2026-12-17: password%3Dv, password%3Av,
# password&#61;v, password&#58;v, password\u003dv, password\x3dv
# all echoed whole.
_CREDENTIAL_SEP = (r"\s*(?:=>|->|\+=|<-|<<|>>|[:=]|%3[da]|&#(?:61|58);"
                   r"|\\u003[da]|\\x3[da]|\s+is\s+"
                   r"|\s+(?:is|was|equals)\s*[:=]"
                   r"|\s+paben\s*[:=]?\s+)\s*")
_CREDENTIAL_PHRASE_KEYS = (
    "password", "passwd", "passphrase", "passcode", "pwd", "cookie",
    "passkey",
    "authorization", r"seed[ _-]*phrase", r"private[ _-]*key",
    "пapoль",  # пароль after the homoglyph fold
    # Multi-word values: a seed/mnemonic/recovery phrase or a bare
    # pass runs to end of line, like a passphrase.
    r"(?<![a-z])pass(?![a-z])", r"(?<=[a-z])(?-i:Pass)(?![a-z])",
    r"(?<![a-z])seed(?![a-z])", r"(?<=[a-z])(?-i:Seed)(?![a-z])",
    r"mnemonic(?:[ _-]*phrase)?", r"recovery[ _-]*phrase",
    # A secret/security answer is a phrase ("my first school"),
    # so its value runs to end of line like a passphrase.
    r"(?:secret|security)(?:[ _-]*question)?[ _-]*answer",
    r"answer[ _-]*to[ _-]*(?:the[ _-]*)?(?:secret|security)"
    r"[ _-]*question",
    r"(?:secret|security)(?-i:Answer)",
    r"(?:mother'?s[ _-]*)?maiden[ _-]*name",
    r"cekpetnый[ _-]*otbet",
    r"otbet[ _-]*na[ _-]*cekpetnый[ _-]*boпpoc",
    r"kontpoльnый[ _-]*otbet",
    r"pass[ _-]*phrase", r"token[ _-]*дoctyпa",
    r"пapoль[ _-]*ot[ _-]*[\w-]+",
    r"пapoль[ _-]*для[ _-]*[\w-]+",
    # A connection string / DSN is a multi-token value
    # ("Server=db;User Id=admin;..."), so it runs to end of line.
    r"connection[ _-]*string", r"(?<![a-z])dsn(?![a-z])",
    r"(?<![a-z])creds?(?![a-z])")
# Bare-space form (probed 2026-12-17: "password alpha123 beta",
# "token alpha123", "пароль альфа123" echoed whole).  A plain
# space is also prose, so this only fires when the value token is
# credential-shaped (6+ chars carrying a digit or symbol) and is
# not an honest neighbour word; then, like a passphrase, it runs
# to end of line.  Pure-word values after a bare space stay a
# named residual: they are indistinguishable from prose.
_CREDENTIAL_BARE_SPACE_RE = re.compile(
    r"(?i)(?<![\w-])([\"']?[\w-]*?(?:"
    + "|".join(_CREDENTIAL_PHRASE_KEYS + (
        "token", "secret", r"secret[ _-]*key", "cekpet",
        # Bare-space qualified forms (same probe: "ключ доступа
        # <v>", "токен доступа <v>", "одноразовый код 123456"
        # echoed; honest "... истёк" has no credential-shaped
        # value and stays).
        r"kлюч[ _-]*дoctyпa", r"oдnopaзobый[ _-]*koд",
        # Bare-space secret answer (same probe: "secret answer
        # <credential-shaped>" echoed; prose controls have no
        # credential-shaped value and stay).
        r"(?:secret|security)[ _-]*answer",
        r"cekpetnый[ _-]*otbet", r"kontpoльnый[ _-]*otbet",
        # Bare-space forms of the signed-URL/OAuth and
        # connection families (probed 2026-12-17: "device code
        # 123456", "product key <v>", "code verifier <v>",
        # "jwt <v>" echoed; policy/count/expired neighbours have
        # no credential-shaped value and stay honest).
        r"(?:device|confirmation|mfa|pairing|user|sms|email"
        r"|whatsapp|security)[ _-]*code",
        r"(?:product|activation|registration|serial|account"
        r"|storage|subscription|ssh|gpg|pgp|consumer|app"
        r"|service)[ _-]*key",
        r"code[ _-]*verifier", r"client[ _-]*assertion",
        # Bare-space qualified key/session families the separator
        # form already knew (probed 2026-12-17: "api key <v>",
        # "x-api-key <v>", "session id <v>", "signing key <v>"
        # echoed; "public key <v>" is not a credential and stays).
        r"(?:api|access|auth|signing|encryption|decryption"
        r"|master|hmac|shared|deploy|license|client|wallet"
        r"|vault|recovery|backup|wpa)[ _-]*key",
        # Bare-space gate/entry/lock/keypad codes and wifi/
        # network keys, plus Russian секретный ключ / bare ключ
        # (probed 2026-12-17: all echoed; qualified ключ доступа
        # stays first so its noun is not eaten as the value).
        r"(?:gate|entry|lock|keypad)[ _-]*code",
        r"(?:wifi|wi[ _-]*fi|network|wlan|hotspot)[ _-]*key",
        r"cekpetnый[ _-]*kлюч", r"kлюч",
        r"session[ _-]*(?:id|key)",
        r"(?<![a-z])jwt(?![a-z])"))
    + r")s?(?:[_-][\w-]*)?[\"']?[ \t]+)"
    r"(?!(?:policy|expired|mismatch|invalid|incorrect|required"
    r"|reset|length|count|status|authentication|verification"
    r"|field|input|change|recovery)\b)"
    r"(?=\S*(?:\d|[._~+/=-]))\S{6,}[^\r\n]*")
# Punctuation/dash/word separators (probed 2026-12-17:
# "password|v", "password;v", "password, v", "password - v",
# "password \u2014 v", "password was v", Russian "пароль это v"
# echoed whole while "password: v" was cut).  A comma or dash is
# also prose, so -- like bare space -- only a credential-shaped
# value (6+ chars with a digit/symbol, or a 4-8 digit code) is
# cut; "password, token and secret are required" and
# "password - policy" stay honest.
_CREDENTIAL_PUNCT_SEP_RE = re.compile(
    r"(?i)(?<![\w-])(" + _CREDENTIAL_KEY
    + r"(?:[ \t]*[,;|/\\~#@][ \t]*|[ \t]+[-\u2013\u2014][ \t]+"
    r"|[ \t]+(?:was|equals|\u044dto)[ \t]+))"
    r"(?!(?:policy|expired|mismatch|invalid|incorrect|required"
    r"|reset|length|count|status|authentication|verification"
    r"|field|input|change|recovery)\b)"
    r"(?:(?=\S*(?:\d|[._~+/=-]))\S{6,}[^\r\n]*|\d{4,8}(?!\d))")
_CREDENTIAL_PATTERNS = (
    # XML-tag form: <password>value</password> (closing tag survives).
    (re.compile(r"(?i)(<[\w.-]*?(?:password|passwd|passphrase|pwd"
                r"|secret|token|api[_-]?key|private[_-]?key"
                r"|access[_-]?key|credential|cookie|authorization"
                r"|(?:otp|totp)(?:[_-]?code)?|pin|cvv|cvc|passkey|auth[_-]?key"
                r"|(?:verification|recovery|backup)[_-]?code"
                r"|session[_-]?(?:id|key)"
                r"|(?<![a-z])pass(?![a-z])|(?<![a-z])seed(?![a-z])"
                r"|mnemonic|(?<![a-z])session(?![a-z])"
                r"|(?<![a-z])sid(?![a-z])|psk|security[_-]?answer"
                r"|secret[_-]?answer|maiden[_-]?name"
                r"|(?<![a-z])creds?(?![a-z])"
                r"|(?:signing|master|encryption|hmac|shared|license"
                r"|deploy)[_-]?key"
                r"|(?:access|unlock|login|reset)[_-]?code"
                r"|code[_-]?verifier|client[_-]?assertion"
                r"|(?:device|confirmation|mfa|pairing|user|sms|email"
                r"|whatsapp|security)[_-]?code"
                r"|(?:product|activation|registration|serial|account"
                r"|storage|subscription|ssh|gpg|pgp|consumer|app"
                r"|service)[_-]?key"
                r"|connection[_-]?string|(?<![a-z])dsn(?![a-z])"
                r"|(?<![a-z])jwt(?![a-z])"
                r")[\w.-]*>)[^<\r\n]*"), "", "core"),
    # URL query/fragment credential parameters (same probe:
    # OAuth callback "?code=<v>&state=..." and signed-URL
    # "?sig="/"&signature=" echoed whole, while bare prose
    # "code: 404" / "email signature: ..." must stay honest --
    # so these names are cut only in query position, value to
    # the next "&" so honest neighbours survive).
    (re.compile(r"(?i)([?&#](?:code|sig|signature)=)[^&\s]*"), "", "="),
    # URL userinfo: greedy to the LAST @ before the path, so a
    # password containing "@" is cut whole; bare token userinfo too.
    (re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)"
                r"(?:[^\s/]*:[^\s/]*@|[A-Za-z0-9._~+/=-]{16,}@)"), "@", "://"),
    # Keyword assignment; value quoted (spaces inside), else one token.
    (re.compile(r"(?i)(?<![\w-])(" + _CREDENTIAL_KEY + _CREDENTIAL_SEP + r")"
                r"(?:\"[^\r\n\"]*\"|'[^\r\n']*'|\"[^\r\n]*|'[^\r\n]*|\S+)"), "", "core"),
    # Bare "key:" only at a word boundary, so monkey/keyboard and
    # key_count stay honest while "key: <v>" is cut (fail closed:
    # a dict-key diagnostic loses its value, never the reverse).
    # Russian bare "ключ:" (folded kлюч) probed 2026-12-17 echoed
    # whole next to the already-closed "ключ доступа:".
    (re.compile(r"(?i)(?<![\w-])([\"']?(?:key|kлюч)[\"']?"
                + _CREDENTIAL_SEP + r")"
                r"(?:\"[^\r\n\"]*\"|'[^\r\n']*'|\S+)"), "", "core"),
    # PEM private-key block (probed 2026-12-17: the experience
    # policy cuts it, this central editor echoed it whole, so
    # every core surface using it leaked the key material).
    # BEGIN line survives as the label; body runs to the END line
    # or, truncated, to end of text.  CERTIFICATE is public and
    # stays honest.
    (re.compile(r"(?i)(-----BEGIN [A-Z0-9 ]*PRIVATE KEY"
                r"(?: BLOCK)?-----)"
                r"(?:[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY"
                r"(?: BLOCK)?-----|[\s\S]*)"), "", "-----begin"),
    # CLI credential flags (probed 2026-12-17: "sshpass -p <v>",
    # "curl -u user:<v>", "mysql -p<v>" echoed whole in command
    # lines; "curl -u user" / "mysql -p db" prompt forms honest).
    (re.compile(r"(?i)(\bsshpass\s+(?:-p[ \t]*|--password[= ]))\S+"),
     "", "sshpass"),
    (re.compile(r"(?i)(\b(?:curl|wget)\b[^\r\n]*?[ \t]"
                r"(?:-u[ \t]*|--user[= ])[\w.@-]+:)\S+"), "", ("curl", "wget")),
    (re.compile(r"(?i)(\b(?:mysql|mysqldump|mariadb)\b[^\r\n]*?"
                r"[ \t]-p)\S+"), "", ("mysql", "mariadb")),
    # Bracket label and value-on-next-line (same probe:
    # "[password] <v>" and "password\n<v>" echoed; credential-
    # shaped value only, so "[password] expired" stays honest).
    (re.compile(r"(?i)(\[(?:password|passwd|passphrase|token"
                r"|secret|api[ _-]*key|пapoль|cekpet|kлюч)\][ \t]*)"
                r"(?!(?:policy|expired|mismatch|invalid|required)\b)"
                r"(?=\S*(?:\d|[._~+/=-]))\S{6,}[^\r\n]*"), "", "core"),
    (re.compile(r'(?i)(?<![\w-])(["\']?[\w-]*?(?:password|passwd'
                r"|passphrase|passcode|pwd|token|secret|пapoль"
                r'|cekpet)s?(?:[_-][\w-]*)?["\']?[ \t]*\r?\n[ \t]*)'
                r"(?!(?:policy|expired|mismatch|invalid|required)\b)"
                r"(?=\S*(?:\d|[._~+/=-]))\S{6,}[^\r\n]*"), "", "core"),
    # "пароль от <v>" with no qualified noun (same probe).
    (re.compile(r"(?i)(?<![\w-])(пapoль[ \t]+ot[ \t]+)"
                r"(?=\S*(?:\d|[._~+/=-]))\S{6,}[^\r\n]*"), "", "core"),
    # Bare Russian "код: 123456" -- digit value only, so
    # "код ошибки: 404" / "код страны: DE" stay honest.
    (re.compile(r"(?i)(?<![\w-])(koд\s*[:=]\s*)\d{4,12}(?!\d)"), "", "core"),
    # Short digit code after a bare space ("security code 1234",
    # "sms code 1234", "pin 1234"): below the bare-space 6-char
    # floor, so a narrow digit-only pattern for qualified code
    # families; "error code 1234" / bare "code 1234" stay honest.
    (re.compile(r"(?i)(?<![\w-])((?:(?:device|confirmation|mfa"
                r"|pairing|sms|email|whatsapp|security|verification"
                r"|recovery|backup|auth|one[ _-]*time|gate|entry"
                r"|lock|keypad)[ _-]*code"
                r"|pin(?:[ _-]*code)?"
                r"|otp|totp"
                # Russian bare digit codes (probed 2026-12-17:
                # "пин 1234", "код подтверждения 123456", "код
                # доступа 123456", bare "код 123456" echoed;
                # "код ошибки 404" / "код страны DE" stay honest
                # -- digit value directly after the label only).
                r"|пиn(?:[ _-]*koд)?|koд[ _-]*пoдtbepждenия"
                r"|koд[ _-]*дoctyпa|oдnopaзobый[ _-]*koд|koд"
                r")[ \t]+)\d{4,8}(?!\d)"), "", "core"),
    # Labelled payment shapes (same probe: card/card_number/
    # credit_card and iban echoed; experience.redaction already
    # cuts card_number -- the central core editor lagged.  Shape
    # only: "card: greeting" / "iban count: 2" stay honest).
    (re.compile(r"(?i)(?<![\w-])((?:[\w-]+[_-])?(?:credit[ _-]*)?"
                r"card(?:[ _-]*(?:number|no|num))?\s*[:=]\s*)"
                r"\d(?:[ -]?\d){12,18}(?!\d)"), "", "card"),
    (re.compile(r"(?i)(?<![\w-])((?:[\w-]+[_-])?iban\s*[:=]\s*)"
                r"[a-z]{2}\d{2}(?:[ ]?[a-z0-9]{4}){2,}"
                r"(?:[ ]?[a-z0-9]{1,3})?\b"), "", "iban"),
    (_CREDENTIAL_PUNCT_SEP_RE, "", "core"),
    (_CREDENTIAL_BARE_SPACE_RE, "", "core"),
    # Bare auth schemes and provider/JWT shapes wherever they appear.
    (re.compile(r"(?i)(\b(?:bearer|basic)\s+)\S+"), "", ("bearer", "basic")),
    (re.compile(
        r"\b(?:sk-(?:proj-|ant-|live-)?[A-Za-z0-9_-]{8,}"
        r"|[srp]k_(?:live|test)_[A-Za-z0-9]{8,}"
        r"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
        r"|(?:AKIA|ASIA)[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}"
        r"|AIza[A-Za-z0-9_-]{20,}|glpat-[A-Za-z0-9_-]{16,}"
        r"|hf_[A-Za-z0-9]{20,}|whsec_[A-Za-z0-9]{16,}"
        r"|SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}"
        r"|xai-[A-Za-z0-9]{16,}"
        r"|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
        r"|\d{6,12}:AA[A-Za-z0-9_-]{30,}"
        # Provider shapes the experience policy already cuts but
        # this central editor echoed bare (probed 2026-12-17):
        # Groq/Replicate/Perplexity, age secret key, DigitalOcean,
        # Linear, Supabase service, Slack xapp, npm, PyPI.
        r"|gsk_[A-Za-z0-9]{20,}|r8_[A-Za-z0-9]{20,}"
        r"|pplx-[A-Za-z0-9]{20,}|AGE-SECRET-KEY-1[0-9A-Z]{50,}"
        r"|dop_v1_[0-9a-f]{64}|lin_api_[A-Za-z0-9]{32,}"
        r"|sbp_[0-9a-f]{40}|xapp-\d-[A-Z0-9]+-\d+-[0-9a-f]{32,}"
        r"|npm_[A-Za-z0-9]{36}|pypi-[A-Za-z0-9_-]{20,})\b"), "", None),
    # Bare password hashes are credential material wherever they
    # appear (bcrypt, unix crypt, argon2 PHC); full structure
    # required, so "$6" prices stay readable.  No leading \b:
    # a boundary before "$" never fires after a space.
    (re.compile(
        r"\$2[aby]\$\d{2}\$[./A-Za-z0-9]{53}"
        r"|\$[156]\$(?:rounds=\d+\$)?[./A-Za-z0-9]{1,16}"
        r"\$[./A-Za-z0-9]{13,}"
        r"|\$y\$[./A-Za-z0-9]+\$[./A-Za-z0-9]+\$[./A-Za-z0-9]+"
        r"|\$argon2(?:id|i|d)\$v=\d+\$m=\d+,t=\d+,p=\d+"
        r"\$[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+"), "", "$"),
)
# Fast-path gate for the credential patterns (probed 2026-12-17:
# honest 50k-char text cost ~390 ms, ~75% in the keyword patterns
# whose lazy [\w-]*? prefix tries ~80 alternatives at every word).
# Every "core"-gated pattern alternative contains one of these
# literal cores in the folded text, so when no core is present the
# pattern cannot match and is skipped -- semantics unchanged,
# differential-fuzzed against the ungated editor.  Other gates are
# a literal (or tuple of literals) the pattern requires, checked
# in the lowercased fold; None means always run.  The dotted /
# dotless i pair is the one (?i) spelling NFKC does not fold, so
# its presence disables gating entirely.
_CREDENTIAL_CORES = (
    "pass", "pwd", "secret", "token", "key", "credential", "cookie",
    "authorization", "session", "seed", "otp", "pin", "cvv", "cvc",
    "auth", "code", "2fa", "пapoль", "cekpet", "kлюч", "koд",
    "cred", "пиn", "mnemonic", "recovery", "sid", "link", "psk",
    "answer", "maiden", "otbet", "kontpoльnый", "bearer",
    "assertion", "signature", "signed", "url", "connection", "dsn",
    "jwt")
_CREDENTIAL_PHRASE_RE = re.compile(
    r"(?i)(?<![\w-])([\"']?[\w-]*?(?:"
    + "|".join(_CREDENTIAL_PHRASE_KEYS)
    + r")s?(?:[_-][\w-]*)?[\"']?" + _CREDENTIAL_SEP + r")"
    r"(?:\"[^\r\n\"]*\"|'[^\r\n']*'|[^\r\n]+)")
_CREDENTIAL_SAFE_SUFFIX = re.compile(
    r"(?i)(?:count|length|size|limit|total|chars|policy|status|expired)"
    r"[\"']?" + _CREDENTIAL_SEP + r"$")


def redact_credential_text(text: str) -> str:
    """Bounded error/log detail with credential material cut out.

    The label (``password=``, ``bolt://``) survives so the failure
    stays diagnosable; the value never does, in any of the spellings
    probed above.  Honest neighbours (``author:``, ``token_count=``,
    ``password policy:``) stay readable.
    """
    plain = strip_invisible_glyphs(_require_str(text))
    folded_chars, origin = [], []
    for i, ch in enumerate(plain):
        if unicodedata.category(ch) in ("Mn", "Me"):
            continue  # combining twin inside a key/value boundary
        for folded in unicodedata.normalize("NFKC", ch):
            folded_chars.append(folded.translate(_CREDENTIAL_HOMOGLYPHS))
            origin.append(i)
    folded = "".join(folded_chars)
    low = folded.lower()
    gating = "\u0131" not in folded and "\u0130" not in folded
    core_open = not gating or any(c in low for c in _CREDENTIAL_CORES)
    spans = []
    for pattern, suffix, gate in ((_CREDENTIAL_PHRASE_RE, "", "core"),) \
            + _CREDENTIAL_PATTERNS:
        if gating and gate is not None:
            if gate == "core":
                if not core_open:
                    continue
            elif _is_real(gate, tuple):
                if not any(g in low for g in gate):
                    continue
            elif gate not in low:
                continue
        for m in pattern.finditer(folded):
            prefix = m.group(1) if m.lastindex else ""
            if prefix and _CREDENTIAL_SAFE_SUFFIX.search(prefix):
                continue
            spans.append((m.start(), m.end(), len(prefix), suffix))
    if not spans:
        return plain
    # Earliest, then longest, wins; overlaps are one credential.
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    out, pos, covered = [], 0, -1
    for start, end, prefix_len, suffix in spans:
        if start < covered:
            continue
        covered = end
        keep_end = origin[start + prefix_len - 1] + 1 if prefix_len \
            else origin[start]
        out.append(plain[pos:keep_end])
        out.append("[redacted]" + suffix)
        pos = origin[end - 1] + 1
    out.append(plain[pos:])
    return "".join(out)
