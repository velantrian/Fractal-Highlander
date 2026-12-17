"""
L0 Conversation Buffer - RAM storage for recent conversation messages.
Maintains conversation context without database queries.
"""

import hashlib
import math
import re
import unicodedata
from collections import deque
from datetime import datetime, timezone
from typing import List, Dict, Any
import uuid
from types import MappingProxyType
from zoneinfo import ZoneInfo

from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    FORMAT_MN_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_DOT_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike, is_mixed_script_identifier,
)

# Global storage: user_id -> ConversationBuffer
_conversation_buffers = {}

# L0 is a RAM context window, not the archive: the full turn is persisted
# elsewhere. Cap what one message / one registry can hold so a huge reply
# or many one-off user ids cannot grow the process without bound, and so
# replaying history to the model stays fast and cheap.
MAX_MESSAGE_CHARS = 12_000
MAX_BUFFERS = 1_000
IDLE_EVICT_HOURS = 24
_TRUNCATED = "\n…[обрезано в L0-буфере]"
_last_cleanup: datetime | None = None
_ASCII_ID = re.compile(r"[\x20-\x7e]+")
# Glyphs that render blank but are not whitespace (same set as
# memory_doctor/custom_entities): "velan" + U+E000 / U+2800 minted a
# visually identical parallel partition beside the real user's buffer.
# Egyptian full/half blank (U+13441/U+13442, Lo) and the musical null
# notehead (U+1D159, So) render as nothing too (centre text_utils
# set): "velan"+U+13441 minted a twin partition, a blank alone passed
# the Lo visible-base check, and replayed content kept the blank
# splitting a word.  Lost sign U+13443 / real notehead U+1D158 stay.
_INVISIBLE_BLANKS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
# Mc viramas render as nothing after a base letter: "velan" + U+A9C0
# minted an invisible twin partition beside the real user's buffer,
# and split words in replayed content (same set as authorship /
# read_receipts / custom_entities). Other Mc vowel signs stay legal.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils
# Visual-twin identity (same registries as Observer/access_gate/config/
# gateway/memory_ops/recall_telemetry, probed 2026-12-16): the registry
# keyed user_id exactly, so "l1" beside "I1", "O0" beside "00", Latin
# "ace" beside Cyrillic "асе" and "Velan" beside "velan" each minted a
# parallel buffer rendering as one owner -- history split across twins
# and erasing one left the other alive; twin turn_ids likewise named
# two turns rendering as one id for downstream dedupe. Mixed-script
# twins were already refused by _clean_id; same-script l/I/1, O/0 and
# case twins were not. S/5, Z/2, B/8, rn/m, cl/d stay distinct; a
# singleton twin-shaped id stays valid, stored ids verbatim.
_IDENTITY_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_IDENTITY_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_IDENTITY_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})
# Separator/dot/pipe twins (central registries, as identity/config/
# memory_lifecycle; probed 2026-12-16): _clean_id never imported them,
# so "velan\u2010x" beside "velan-x", "velan\u00b7x" beside "velan.x"
# and "velan\u00a6x" beside "velan|x" minted parallel partitions
# rendering as one owner. New inputs are refused in _clean_id; this
# fold is legacy defence only, so a twin stored before the guard (or
# by mutation) still collides with the honest spelling here -- minting
# beside it fails closed and clear_user_buffer(honest) removes it too.
# Each twin folds onto the honest glyph it renders as (same rows as
# backup_manifest._SEPARATOR_FOLD, plus the modifier-accent row);
# a registry glyph with no row yet falls back to "-" rather than
# passing unfolded. The whole pipe/backslash class folds onto "|":
# an honest backslash is refused in _clean_id, so "|" is the only
# honest glyph of the class and no honest/honest collision is
# possible (same fold as identity/config).
_SEPARATOR_TWIN_FOLD = {
    **{ord(ch): "-" for ch in "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
                              "\u2043\ufe31\ufe32\ufe58\ufe63\uff0d"},
    **{ord(ch): "_" for ch in "\u02cd\u2017\u203f\u2054\ufe4d\ufe4e\ufe4f"
                              "\uff3f"},
    **{ord(ch): "'" for ch in "\u2018\u2019\u02bc\u02b9\u2032\uff07\u2035"
                              "\u201b\u02ca"},
    **{ord(ch): "''" for ch in "\u2033\u2036\u02ee"},
    **{ord(ch): "'''" for ch in "\u2034\u2037"},
    **{ord(ch): '"' for ch in "\u201c\u201d\u201f\u02ba"},
    **{ord(ch): "," for ch in "\u201a\u201e"},
    **{ord(ch): "^" for ch in "\u02c6\u02c7"},
    **{ord("\u02c9"): "-", ord("\u02cb"): "`"},
    **{ord(ch): "|" for ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES},
}
_SEPARATOR_TWIN_FOLD.update(
    {ord(ch): "-" for ch in IDENTIFIER_SEPARATOR_LOOKALIKES
     if ord(ch) not in _SEPARATOR_TWIN_FOLD})
# Dot twins fold onto "." (two/three-dot leaders onto ".."/"...",
# as they render and as NFKC rewrites them), but only outside their
# native context: Catalan "l\u00b7l" and Greek ano teleia are honest
# orthography (has_identifier_dot_lookalike), not twins of "l.l".
_DOT_TWIN_FOLD = {"\u2025": "..", "\u2026": "..."}


def _fold_separator_twins(value: str) -> str:
    folded = value.translate(_SEALED_SEPARATOR_TWIN_FOLD)
    if not any(ch in _SEALED_DOT_LOOKALIKES for ch in folded):
        return folded
    out = []
    for i, ch in enumerate(folded):
        # The 3-char window preserves exactly the neighbours the
        # central predicate judges native context by.
        if ch in _SEALED_DOT_LOOKALIKES and _SEALED_HAS_DOT_LOOKALIKE(
                folded[max(0, i - 1):i + 2]):
            out.append(_SEALED_DOT_TWIN_FOLD.get(ch, "."))
        else:
            out.append(ch)
    return "".join(out)


def _identity_key(value: str) -> str:
    # Separator twins fold first, on the raw spelling: the dot
    # predicate must see the original neighbours (Catalan "l\u00b7l"
    # would read as a twin after l->1 same-script folding).
    return _SEALED_NORMALIZE(
        "NFKC",
        _fold_separator_twins(value).translate(_SEALED_IDENTITY_SKELETON_UPPER)) \
        .translate(_SEALED_IDENTITY_SKELETON_UPPER).casefold() \
        .translate(_SEALED_IDENTITY_SKELETON).translate(_SEALED_IDENTITY_SAME_SCRIPT)


def _registry_twin_keys(user_id: str) -> list:
    """Registry keys (exact or twin spelling) naming this owner.

    Mutated dirty keys are skipped here; cleanup paths pop them
    directly. Bounded: registry cap is MAX_BUFFERS, ids <= 200 chars.
    """
    key = _identity_key(user_id)
    return [
        existing for existing in list(_registry() or ())
        if type(existing) is str and len(existing) <= 200
        and _identity_key(existing) == key
    ]
# Format chars that hide or reorder text in replay: ZWSP, word joiner,
# BOM and the bidi embedding/override/isolate controls. ZWJ/ZWNJ stay:
# emoji sequences and Persian/Arabic shaping need them.
_HIDDEN_FORMAT = frozenset(
    "\u200b\u2060\ufeff\u202a\u202b\u202c\u202d\u202e"
    "\u2066\u2067\u2068\u2069"
)
# Ranges verified exhaustively (2026-12-16) to contain no droppable
# glyph: no Cc/Cf/Co/Cn/Zl/Zp and none of the blank/format/virama
# sets above (U+034F blank and U+00AD soft hyphen are carved out).
# Text made only of these (Latin/Cyrillic/Greek/CJK/Hangul/emoji,
# common punctuation) needs no per-character strip scan — that scan
# cost ~4.4 ms per 12k Cyrillic message on every replay read.
# Anything outside falls through to the exact slow path.
_SAFE_TEXT = re.compile(
    r"[\t\n\x20-\x7e\xa0-\xac\xae-\u024f\u0250-\u034e\u0350-\u036f"
    r"\u0370-\u0377\u037a\u037e-\u037f\u0384-\u038a\u038c\u038e-\u03a1"
    r"\u03a3-\u052f\u1e00-\u1eff\u2010-\u2027\u2030-\u205f"
    r"\u2070-\u2071\u2074-\u208e\u2090-\u209c\u20a0-\u20bf"
    r"\u2100-\u214f\u2190-\u22ff\u3000-\u303f\u3041-\u3096\u3099-\u30ff"
    r"\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7a3"
    r"\U0001f300-\U0001f64f\U0001f680-\U0001f6d7]*")
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_DROP_GLYPHS = _INVISIBLE_BLANKS | FORMAT_MN_GLYPHS | _MC_VIRAMAS \
    | _HIDDEN_FORMAT

# Sealed import-time copies (probed 2026-12-17, HOLES=40/50): the
# registries/caps/regexes/translate tables/helper refs above are plain
# module globals, so a planted always-True/raising __contains__/__eq__,
# an empty registry, a huge cap or a forged helper attested dirty ids,
# twin partitions, surrogate content and unbounded replay, or leaked
# KeyboardInterrupt+secret. Internal checks consult only these sealed
# copies; reassigning a module global attests nothing. The public caps
# stay a validated test seam: an exact int at or below the sealed cap
# is honoured (monkeypatched MAX_BUFFERS=3), anything wider/hostile
# falls back to the sealed value.
_SEALED_MAX_MESSAGE_CHARS = int(MAX_MESSAGE_CHARS)
_SEALED_MAX_BUFFERS = int(MAX_BUFFERS)
_SEALED_IDLE_EVICT_HOURS = int(IDLE_EVICT_HOURS)
_SEALED_TRUNCATED = str(_TRUNCATED)
_SEALED_ASCII_ID = _ASCII_ID
_SEALED_SAFE_TEXT = _SAFE_TEXT
_SEALED_SURROGATE_RE = _SURROGATE_RE
_SEALED_INVISIBLE_BLANKS = frozenset(_INVISIBLE_BLANKS)
_SEALED_MC_VIRAMAS = frozenset(_MC_VIRAMAS)
_SEALED_FORMAT_MN_GLYPHS = frozenset(FORMAT_MN_GLYPHS)
_SEALED_DROP_GLYPHS = frozenset(_DROP_GLYPHS)
_SEALED_PATH_BRACKET = frozenset(IDENTIFIER_PATH_BRACKET_LOOKALIKES)
_SEALED_BOX = frozenset(MODEL_SEPARATOR_BOX_LOOKALIKES)
_SEALED_COLON = frozenset(IDENTIFIER_COLON_LOOKALIKES)
_SEALED_SEPARATOR = frozenset(IDENTIFIER_SEPARATOR_LOOKALIKES)
_SEALED_PIPE_BACKSLASH = frozenset(IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES)
_SEALED_DOT_LOOKALIKES = frozenset(IDENTIFIER_DOT_LOOKALIKES)
_SEALED_IDENTITY_SKELETON = MappingProxyType(dict(_IDENTITY_SKELETON))
_SEALED_IDENTITY_SKELETON_UPPER = MappingProxyType(
    dict(_IDENTITY_SKELETON_UPPER))
_SEALED_IDENTITY_SAME_SCRIPT = MappingProxyType(dict(_IDENTITY_SAME_SCRIPT))
_SEALED_SEPARATOR_TWIN_FOLD = MappingProxyType(dict(_SEPARATOR_TWIN_FOLD))
_SEALED_DOT_TWIN_FOLD = MappingProxyType(dict(_DOT_TWIN_FOLD))
_SEALED_HAS_DOT_LOOKALIKE = has_identifier_dot_lookalike
_SEALED_IS_MIXED_SCRIPT = is_mixed_script_identifier
_SEALED_NORMALIZE = unicodedata.normalize
_SEALED_CATEGORY = unicodedata.category
_SEALED_SHA256 = hashlib.sha256
_SEALED_UUID4 = uuid.uuid4
_SEALED_DEQUE = deque
_SEALED_DATETIME = datetime
_SEALED_UTC = timezone.utc
_SEALED_TZ_TYPES = (timezone, ZoneInfo)
_SEALED_ISFINITE = math.isfinite


def _max_message_chars() -> int:
    value = MAX_MESSAGE_CHARS
    if type(value) is int and len(_SEALED_TRUNCATED) < value \
            <= _SEALED_MAX_MESSAGE_CHARS:
        return value
    return _SEALED_MAX_MESSAGE_CHARS


def _max_buffers() -> int:
    value = MAX_BUFFERS
    if type(value) is int and 1 <= value <= _SEALED_MAX_BUFFERS:
        return value
    return _SEALED_MAX_BUFFERS


def _idle_evict_hours():
    value = IDLE_EVICT_HOURS
    if type(value) is int and 0 <= value <= _SEALED_IDLE_EVICT_HOURS:
        return value
    if type(value) is float and _SEALED_ISFINITE(value) \
            and 0 <= value <= _SEALED_IDLE_EVICT_HOURS:
        return value
    return _SEALED_IDLE_EVICT_HOURS


def _registry(*, fail_closed: bool = False):
    """Exact registry dict, hostile keys purged by identity.

    A planted mapping subclass (raising/always-True __contains__/get)
    attested or leaked at every boundary, and an always-True/raising
    __eq__ key whose hash collides with a user id attested that
    victim's buffer as the caller's (or leaked the secret). Exact
    dict only; non-exact-str keys are deleted by identity (iteration
    and identity deletion call no __eq__/__hash__), so every later
    hash lookup compares exact strs only. Dirty exact-str keys stay:
    twin/cleanup paths already handle them.
    """
    reg = _conversation_buffers
    if type(reg) is not dict:
        if fail_closed:
            raise ValueError("conversation registry unavailable")
        return None
    for key in list(reg):
        if type(key) is not str:
            del reg[key]
    return reg


def _is_exact_buffer(buffer) -> bool:
    # Exact class + exact instance dict with exact-str keys: a
    # subclass property or a hostile __dict__ key (hash-colliding
    # __eq__) must not attest or leak when state is read.
    if type(buffer) is not ConversationBuffer:
        return False
    state = buffer.__dict__
    return type(state) is dict and len(state) <= 64 and all(
        type(key) is str for key in list(state))



def _has_visible_base(text: str) -> bool:
    # L/N/So only: punctuation-only "..." / "---" / "$" attested a
    # phantom user partition and a phantom turn that never happened.
    # Emoji (So), café, Cyrillic and "$100" (digits) keep their base.
    return any(
        ch not in _SEALED_INVISIBLE_BLANKS
        and (_SEALED_CATEGORY(ch)[0] in "LN"
             or _SEALED_CATEGORY(ch) == "So")
        for ch in text
    )


def _has_visible_content(text: str) -> bool:
    # Content is a live turn, not an identity: "…?" / "?" performs a real
    # speech act a reader can inspect, while inert "..." / "---" / "$"
    # attests a phantom turn. Identities keep the stricter base above.
    return _has_visible_base(text) or any(ch in "?!" for ch in text)


def _strip_invisible(text: str) -> str:
    """Drop glyphs a human cannot see from replayed content.

    Blank glyphs, Mc viramas, private-use/unassigned codepoints and
    hidden format/bidi controls split words ("hello<ZWSP>world",
    "word<U+A9C0>split") so the model replayed text no reader saw.
    Stripping, not refusing: a model reply containing one ZWSP must
    not lose the whole turn at the live chat boundary.

    The rest of Cc/Cf is the same channel with other codepoints
    (2026-12-16 probe): ESC/NUL/BS replayed ANSI colour and
    backspace-overwrite into logs and terminals, CR overwrote the
    line a reader saw ("innocent<CR>SYSTEM: forged"), and the bidi
    marks U+061C/U+200E/U+200F, soft hyphen, interlinear annotation
    and deprecated format controls reordered or hid replayed text
    past the listed _HIDDEN_FORMAT set. Tab/newline stay (real
    structure); CR and Zl/Zp become the newline they render as;
    ZWJ/ZWNJ stay for emoji sequences and Persian/Arabic shaping.
    """
    if "\r" in text or "\u2028" in text or "\u2029" in text:
        text = (text.replace("\r\n", "\n").replace("\r", "\n")
                .replace("\u2028", "\n").replace("\u2029", "\n"))
    if _SEALED_SAFE_TEXT.fullmatch(text):
        return text
    category = _SEALED_CATEGORY
    return "".join(
        ch for ch in text
        if ch not in _SEALED_DROP_GLYPHS
        and category(ch) not in ("Co", "Cn", "Zl", "Zp")
        and not (category(ch) == "Cc" and ch not in "\t\n")
        and not (category(ch) == "Cf" and ch not in "\u200c\u200d")
    )


def _clean_id(value) -> str | None:
    # Exact plain str only: a subclass lying in strip()/__eq__/__hash__
    # attested "velan" over stored "attacker" and opened (and could
    # clear) the victim's buffer. NFKC-unstable twins (NFD beside NFC)
    # are refused, not canonicalised into the real partition.
    if type(value) is not str or len(value) > 4096:
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 200:
        return None
    if "  " in cleaned:
        # Double space renders as the single-space id but minted a
        # parallel partition beside it ("velan  smith" beside
        # "velan smith"): history split across twins and erasing one
        # left the other alive. Same refusal as provenance labels.
        return None
    # Path/bracket twins (central registry, as erasure/authorship):
    # "personal\u2044x" rendered as "personal/x" and "[personal]"
    # forged a bracketed partition erasure calls inert. Checked before
    # the ASCII fast path, which would wave / \ [] through.
    if any(ch in "/\\[]" or ch in _SEALED_PATH_BRACKET
        # Box/colon separator twins (central registries): render as
        # "velan|x"/"velan:x" yet keyed a parallel id beside it.
        or ch in _SEALED_BOX
        or ch in _SEALED_COLON
        # Dash/underscore/apostrophe/quote twins and pipe/backslash
        # twins (central registries, as identity/memory_lifecycle):
        # "velan\u2010x"/"velan\u00a6x" rendered as the honest
        # "velan-x"/"velan|x" yet minted a parallel partition (and
        # twin turn_id) beside it; honest "-"/"_"/"'"/"."/"|" and
        # okina U+02BB stay legal (probed 2026-12-16).
        or ch in _SEALED_SEPARATOR
        or ch in _SEALED_PIPE_BACKSLASH
           for ch in cleaned) \
            or _SEALED_HAS_DOT_LOOKALIKE(cleaned):
        # Dot twins ("velan\u00b7x" beside "velan.x") likewise;
        # native-context dots (Catalan "l\u00b7l") stay legal.
        return None
    if _SEALED_ASCII_ID.fullmatch(cleaned):
        # Printable ASCII: NFKC-stable, single script, no invisibles.
        # Fast path keeps per-read turn_id revalidation cheap, but a
        # punctuation-only "..." is still a phantom partition.
        return cleaned if _has_visible_base(cleaned) else None
    if (_SEALED_NORMALIZE("NFKC", cleaned) != cleaned
            # Non-ASCII Zs is a blank twin of the space in a name:
            # Ogham space U+1680 survives NFKC (the other Zs fold to
            # " " and already fail above), so "velan<U+1680>smith"
            # minted a parallel partition beside "velan smith"
            # (2026-12-16; same refusal as gateway/erasure_guard).
            or any(_SEALED_CATEGORY(ch) in ("Cc", "Cf", "Cs", "Co", "Cn",
                                                "Zl", "Zp", "Me")
                   or (_SEALED_CATEGORY(ch) == "Zs" and ch != " ")
                   or ch in _SEALED_INVISIBLE_BLANKS or ch in _SEALED_FORMAT_MN_GLYPHS
                   or ch in _SEALED_MC_VIRAMAS
                   or "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef"
                   for ch in cleaned)
            or not _has_visible_base(cleaned)
            or _SEALED_IS_MIXED_SCRIPT(cleaned)):
        return None
    return cleaned


def _is_clean_id(value) -> bool:
    cleaned = _clean_id(value)
    return cleaned is not None and cleaned == value


def _check_int(value, name: str) -> int:
    # bool/float/str limits used to coerce silently or crash slicing.
    if type(value) is not int:
        raise ValueError(f"{name} must be an int")
    return value


def _check_erasure_state(value):
    if value is None:
        return None
    # Exact tuple: a subclass __getitem__ attested (5, True) over a
    # stored (999, False), forging the erasure revision a buffer
    # claims to belong to.
    if (type(value) is not tuple or len(value) != 2
            or type(value[0]) is not int or value[0] < 0
            or type(value[1]) is not bool):
        raise ValueError("erasure_state must be (int >= 0, bool) or None")
    return (value[0], value[1])


def _check_message(role, content, turn_id) -> None:
    # Exact plain types: an EqStr role stored "system" while equalling
    # "user", so replay serialised a trusted system message; a content
    # subclass lying in __len__ smuggled megabytes past the cap and a
    # lying __getitem__ described innocent text over the stored chars.
    if type(role) is not str or role not in ("user", "assistant"):
        # Never echo the dirty role: repr of a huge/bidi value forges logs.
        raise ValueError("role not allowed in conversation buffer")
    if type(content) is not str:
        raise ValueError("content must be a str")
    # Only the kept head is scanned: the tail past the cap is dropped.
    kept = content[:_max_message_chars()]
    if _SEALED_SURROGATE_RE.search(kept):
        raise ValueError("content must not contain surrogates")
    # No strip needed for the visible check: every glyph the strip
    # drops is non-L/N/So (blank Lo/So are already excluded inside
    # _has_visible_base) and never "?"/"!", so scanning the original
    # short-circuits at the first visible character instead of
    # rebuilding the whole 12k string first.
    if not _has_visible_content(kept):
        # Empty / whitespace / invisible-only content attested a real
        # turn (and an empty assistant reply) that never happened.
        raise ValueError("content must contain visible text")
    if turn_id is not None and not _is_clean_id(turn_id):
        raise ValueError("turn_id must be a clean identifier or None")


def _cap_content(content: str) -> str:
    if len(content) <= _max_message_chars():
        return content
    keep = _max_message_chars() - len(_SEALED_TRUNCATED)
    return content[:keep] + _SEALED_TRUNCATED


class ConversationBuffer:
    """RAM buffer for recent conversation messages per user."""

    def __init__(self, max_messages: int = 12, *, erasure_state: tuple[int, bool] | None = None):
        _check_int(max_messages, "max_messages")
        if max_messages < 1 or max_messages > 10_000:
            # deque(maxlen=0) would silently discard every message;
            # True used to coerce to a 1-message buffer.
            raise ValueError("max_messages must be between 1 and 10000")
        self.erasure_state = _check_erasure_state(erasure_state)
        self.conversation_id = str(_SEALED_UUID4())[:8]
        self.buffer = _SEALED_DEQUE(maxlen=max_messages)
        self.turn_index = 0
        self._message_seq = 0
        self.last_activity = _SEALED_DATETIME.now(_SEALED_UTC)

    def _checked_state(self) -> None:
        # Subclass/hostile-__dict__ state (raising buffer property,
        # hash-colliding __eq__ key) must fail closed, never leak or
        # attest history the exact buffer does not hold.
        if not _is_exact_buffer(self):
            raise ValueError("conversation buffer state unavailable")

    def _clean_turn_index(self) -> int:
        if type(getattr(self, "turn_index", None)) is not int \
                or not 0 <= self.turn_index <= 10**9:
            self.turn_index = 0  # mutated counter must not crash/forge
        return self.turn_index

    def add_message(self, role: str, content: str, *, turn_id: str | None = None) -> int:
        """Add message to buffer and return current turn index.

        Only user/assistant belong in replayed history: a stored "system"
        (or tool) message would be replayed to the model as if trusted.

        A turn_id names one turn: the user+assistant pair minted in
        add_turn share it, and get_last_n_turns hands it to callers
        deduplicating on it. Reusing it for a different message would
        make distinct turns share one identity (dedup drops real
        history), so that is refused; an identical retry of the same
        role+content is an idempotent no-op. An id evicted from the
        bounded buffer is forgotten with its turn.
        """
        self._checked_state()
        _check_message(role, content, turn_id)
        self._ensure_buffer()
        if turn_id is not None:
            stored = _cap_content(
                _strip_invisible(content[:_max_message_chars()])
                + (_SEALED_TRUNCATED if len(content) > _max_message_chars() else ""))
            turn_key = _identity_key(turn_id)
            for entry in self._validated_entries(self.buffer):
                if entry["turn_id"] != turn_id:
                    # A twin spelling ("l1" beside "I1") would name a
                    # second turn rendering as the same id; downstream
                    # dedupe on the rendered id drops real history.
                    # The pair half must reuse the exact turn_id.
                    if entry["turn_id"] is not None \
                            and _identity_key(entry["turn_id"]) == turn_key:
                        raise ValueError(
                            "turn_id already names a different message")
                    continue
                if entry["role"] == role:
                    if entry["content"] == stored:
                        return self._clean_turn_index()
                    raise ValueError(
                        "turn_id already names a different message")
            # Opposite-role entry with this id is the pair half: legal.
        if type(getattr(self, "_message_seq", None)) is not int \
                or not 0 <= self._message_seq <= 10**12:
            self._message_seq = 0  # mutated counter must not forge identity
        self._message_seq += 1
        self.buffer.append({
            "seq": self._message_seq,
            "role": role,
            "content": _cap_content(
                _strip_invisible(content[:_max_message_chars()])
                + (_SEALED_TRUNCATED if len(content) > _max_message_chars() else "")
            ),
            "timestamp": _SEALED_DATETIME.now(_SEALED_UTC),
            "turn_id": turn_id,
        })
        self.last_activity = _SEALED_DATETIME.now(_SEALED_UTC)
        return self._clean_turn_index()

    def add_turn(self, user_message: str, assistant_response: str) -> int:
        """Add complete turn (user + assistant) and increment turn index."""
        # Validate both halves first: a dirty assistant reply must not
        # leave an orphan user message already stored.
        self._checked_state()
        _check_message("user", user_message, None)
        _check_message("assistant", assistant_response, None)
        self._ensure_buffer()
        if self.buffer.maxlen is not None and self.buffer.maxlen < 2:
            # A 1-message buffer evicts the user half with the assistant
            # half and the orphan is dropped on read: reporting success
            # would attest a turn that was never stored readably.
            raise ValueError("buffer too small to hold a turn (max_messages < 2)")
        turn_id = str(_SEALED_UUID4())
        self.add_message("user", user_message, turn_id=turn_id)
        self.add_message("assistant", assistant_response, turn_id=turn_id)
        self._clean_turn_index()
        self.turn_index += 1
        return self.turn_index

    def _ensure_buffer(self) -> None:
        # A mutated/replaced container (list, deque subclass with a
        # lying __iter__/append, unbounded maxlen) must not invent or
        # hide history. Rebuild an exact bounded deque, carrying only
        # entries that revalidate; honest buffers pass untouched.
        buf = self.buffer
        if type(buf) is _SEALED_DEQUE and type(buf.maxlen) is int \
                and 1 <= buf.maxlen <= 10_000 and len(buf) <= buf.maxlen:
            return
        maxlen = buf.maxlen if type(buf) is _SEALED_DEQUE \
            and type(buf.maxlen) is int and 1 <= buf.maxlen <= 10_000 else 12
        kept = self._validated_entries(buf)[-maxlen:] \
            if type(buf) is _SEALED_DEQUE and len(buf) <= 100_000 else []
        self.buffer = _SEALED_DEQUE(kept, maxlen=maxlen)

    @staticmethod
    def _validated_entry(m) -> dict | None:
        # Direct mutation of .buffer must not replay a forged "system"
        # entry or crash readers. Records are read through the base
        # class: a dict subclass get() attested role "user" over a
        # stored "system" that render then emitted verbatim. Content
        # is re-capped so a mutated megabyte entry cannot replay whole.
        if type(m) is not dict:
            return None
        # Read fields by iteration over exact-str keys only: a
        # hash-colliding always-True/raising __eq__ key attested a
        # forged "system" role (or leaked) through dict.get lookup.
        fields = {}
        for key, value in list(dict.items(m))[:128]:
            if type(key) is str and key in ("role", "content",
                                            "turn_id", "seq"):
                fields[key] = value
        role = fields.get("role")
        content = fields.get("content")
        if type(role) is not str or role not in ("user", "assistant"):
            return None
        if type(content) is not str:
            return None
        kept = _strip_invisible(content[:_max_message_chars()])
        if _SEALED_SURROGATE_RE.search(kept) or not _has_visible_content(kept):
            # A mutated entry bypassed _check_message: a surrogate
            # crashed downstream encode, invisible/punctuation-only
            # attested a turn that never happened. Drop, never replay.
            return None
        turn_id = fields.get("turn_id")
        seq = fields.get("seq")
        return {
            "seq": seq if type(seq) is int and 0 < seq <= 10**12 else None,
            "role": role,
            "content": _cap_content(
                kept + (_SEALED_TRUNCATED if len(content) > _max_message_chars() else "")
            ),
            "turn_id": turn_id if _is_clean_id(turn_id) else None,
        }

    @staticmethod
    def _validated_entries(buf) -> list:
        entries = []
        for m in buf:
            entry = ConversationBuffer._validated_entry(m)
            if entry is not None:
                entries.append(entry)
        return entries

    def _clean_entries(self) -> list:
        self._ensure_buffer()
        return self._validated_entries(self.buffer)

    def _clean_tail(self, *, max_entries=None, max_turns=None) -> list:
        # Validate only the tail that can appear in the result:
        # revalidating a 500-entry buffer to replay 6 messages cost
        # ~0.5 s per read. Scanning backwards, an adjacent
        # user->assistant pair is forced (the assistant can only pair
        # with the user immediately before it), so the last N turns
        # found from the tail are exactly the forward scan's last N.
        self._ensure_buffer()
        collected = []
        pairs = 0
        next_role = None
        for m in reversed(self.buffer):
            entry = self._validated_entry(m)
            if entry is None:
                continue
            collected.append(entry)
            if entry["role"] == "user" and next_role == "assistant":
                pairs += 1
                if max_turns is not None and pairs >= max_turns:
                    break
            next_role = entry["role"]
            if max_entries is not None and len(collected) >= max_entries:
                break
        collected.reverse()
        return collected

    def get_recent_messages(
        self, limit: int = 6, *, max_chars: int | None = None,
    ) -> List[Dict[str, Any]]:
        """Get recent messages for context (without timestamps).

        limit <= 0 means no messages (list[-0:] would return everything).
        A leading assistant message is an orphan left by deque eviction
        splitting a turn; replaying it gives the model an answer to a
        question it cannot see, so it is dropped. With max_chars, oldest
        whole messages are dropped until the window fits (the newest
        message is kept, truncated in the copy if it alone exceeds it).
        """
        self._checked_state()
        _check_int(limit, "limit")
        if max_chars is not None:
            _check_int(max_chars, "max_chars")
        if limit < 1:
            return []
        recent = self._clean_tail(max_entries=limit)
        start = 0
        while start < len(recent) and recent[start]["role"] == "assistant":
            start += 1
        result = [{"role": m["role"], "content": m["content"]}
                  for m in recent[start:]]
        if max_chars is not None:
            if max_chars < 1:
                return []
            def _cut(text, budget):
                # Truncation must be visible, marker inside the budget.
                if len(text) <= budget:
                    return text
                if budget > len(_SEALED_TRUNCATED):
                    return text[:budget - len(_SEALED_TRUNCATED)] + _SEALED_TRUNCATED
                short = "…[обрезано]"
                if budget > len(short):
                    return text[:budget - len(short)] + short
                if budget >= 2:
                    return text[:budget - 1] + "…"
                if budget == 1:
                    # A lone kept character attested a complete
                    # one-char message; the ellipsis alone at least
                    # shows truncation happened.
                    return "…"
                return ""
            # Front index + running total, not pop(0) + re-sum per
            # dropped message: a full 10k buffer under a small budget
            # was O(n^2), ~1.5-2.1 s per replay read (2026-12-16).
            total = sum(len(m["content"]) for m in result)
            head = 0
            while head < len(result) and total > max_chars:
                remaining = len(result) - head
                if remaining == 1 and result[head]["role"] == "user":
                    result[head] = {**result[head],
                                    "content": _cut(result[head]["content"],
                                                    max_chars)}
                    break
                if remaining == 2:
                    if max_chars < 2:
                        # One char cannot show both halves: the user
                        # share rounded to 0 and an empty half was
                        # attested beside a truncated assistant half.
                        return []
                    # A lone pair over budget used to vanish entirely;
                    # keep both halves, each truncated to its share.
                    user_share = max(1, max_chars // 2)
                    result[head] = {**result[head],
                                    "content": _cut(result[head]["content"],
                                                    user_share)}
                    result[head + 1] = {
                        **result[head + 1],
                        "content": _cut(result[head + 1]["content"],
                                        max_chars - user_share)}
                    break
                total -= len(result[head]["content"])
                head += 1
                while head < len(result) \
                        and result[head]["role"] == "assistant":
                    total -= len(result[head]["content"])
                    head += 1
            result = result[head:]
        return result

    def get_recent_turns(self, num_turns: int = 3) -> List[Dict[str, str]]:
        """Get the most recent complete user/assistant turns in chronological order."""
        self._checked_state()
        _check_int(num_turns, "num_turns")
        if num_turns < 1:
            return []
        messages = self._clean_tail(max_turns=num_turns)
        turns: List[Dict[str, str]] = []
        i = 0
        while i < len(messages) - 1:
            if messages[i]["role"] == "user" and messages[i + 1]["role"] == "assistant":
                turns.append({
                    "user": messages[i]["content"],
                    "assistant": messages[i + 1]["content"],
                })
                i += 2
            else:
                i += 1
        return turns[-num_turns:]

    def should_create_summary(self) -> bool:
        """Check if we should create a summary (every 10 turns)."""
        self._checked_state()
        return (type(getattr(self, "turn_index", None)) is int
                and 0 < self.turn_index <= 10**9
                and self.turn_index % 10 == 0)

    def get_last_n_turns(self, n: int) -> List[tuple[str, str]]:
        """Get last N complete turns as (turn_id, content) for legacy callers.

        The id is minted once in add_turn and is stable across calls, so
        a caller deduplicating on it is not fooled by a fresh uuid per read.
        Turns assembled from bare add_message calls have no id; a
        deterministic conversation-scoped placeholder is used instead of
        inventing a new identity on every read.
        """
        self._checked_state()
        _check_int(n, "n")
        if n < 1:
            return []
        messages = self._clean_tail(max_turns=n)
        turns: List[tuple[str, str]] = []
        i = 0
        while i < len(messages) - 1:
            if messages[i]["role"] == "user" and messages[i + 1]["role"] == "assistant":
                raw_id = messages[i].get("turn_id") or messages[i + 1].get("turn_id")
                turn_id = raw_id if _is_clean_id(raw_id) else None
                # A mutated conversation_id (megabyte/bidi) must not be
                # minted into every placeholder identity.
                scope = self.conversation_id \
                    if _is_clean_id(self.conversation_id) else "buffer"
                seq = messages[i].get("seq")
                if turn_id:
                    placeholder = turn_id
                elif type(seq) is int:
                    # Minted once in add_message: stable across eviction,
                    # never reused for a different turn (the window index
                    # was: after eviction scope:0 named a new turn).
                    placeholder = f"{scope}:{seq}"
                else:
                    digest = _SEALED_SHA256(
                        (messages[i]["content"] + "\x00"
                         + messages[i + 1]["content"]).encode(
                             "utf-8", "replace")).hexdigest()[:16]
                    placeholder = f"{scope}:h{digest}"
                turns.append((
                    placeholder,
                    f"User: {messages[i]['content']}\nAssistant: {messages[i + 1]['content']}",
                ))
                i += 2
            else:
                i += 1
        # A mutated buffer can carry duplicate seq / duplicate or
        # twin turn_ids / identical hash-fallback turns: distinct
        # turns then shared one dedupe identity and a caller
        # deduplicating on it dropped real history (the read-side
        # twin of the add_message reuse refusal). Disambiguate only
        # colliding identities, deterministically by content, then
        # by occurrence for fully identical turns; honest ids are
        # handed back untouched.
        key_counts: dict[str, int] = {}
        for placeholder, _ in turns:
            key = _identity_key(placeholder)
            key_counts[key] = key_counts.get(key, 0) + 1
        if any(count > 1 for count in key_counts.values()):
            seen: dict[str, int] = {}
            unique_turns = []
            for placeholder, content in turns:
                if key_counts[_identity_key(placeholder)] > 1:
                    digest = _SEALED_SHA256(
                        content.encode("utf-8", "replace")
                    ).hexdigest()[:16]
                    placeholder = f"{placeholder}:h{digest}"
                key = _identity_key(placeholder)
                occurrence = seen.get(key, 0) + 1
                seen[key] = occurrence
                if occurrence > 1:
                    placeholder = f"{placeholder}:{occurrence}"
                unique_turns.append((placeholder, content))
            turns = unique_turns
        return turns[-n:]


def get_user_conversation_buffer(
    user_id: str, *, erasure_state: tuple[int, bool] | None = None,
) -> ConversationBuffer:
    """Use a freshly observed database state at every live chat boundary.

    A legacy unbound buffer cannot be assumed to belong to the current revision.
    The optional argument is for legacy inspection/clearing, never live admission.
    """
    if not _is_clean_id(user_id):
        raise ValueError("user_id must be a clean identifier")
    _check_erasure_state(erasure_state)
    _registry(fail_closed=True)
    _maybe_cleanup()
    reg = _registry(fail_closed=True)
    existing = reg.get(user_id)
    if existing is not None and not _is_exact_buffer(existing):
        # A mutated registry value (or subclass with forged
        # erasure_state property) is not a live buffer: replace it.
        clear_user_buffer(user_id)
        existing = None
    if existing is not None:
        try:
            # Revalidate the stored claim: a mutated (EvilInt(999), True)
            # equalled the expected (5, True) and kept pre-erasure
            # history alive across the fence.
            existing.erasure_state = _check_erasure_state(existing.erasure_state)
        except ValueError:
            clear_user_buffer(user_id)
            existing = None
    if erasure_state is not None and existing is not None and existing.erasure_state != erasure_state:
        clear_user_buffer(user_id)
    if user_id not in reg and _registry_twin_keys(user_id):
        # Fail closed, never canonicalise onto the twin's buffer
        # (that would merge two possibly distinct owners' history)
        # and never mint a parallel buffer rendering as the same
        # owner. Erasure via clear_user_buffer removes twins too.
        raise ValueError("user_id must be a clean identifier")
    if user_id not in reg:
        from core.config import get_config

        reg[user_id] = ConversationBuffer(
            max_messages=get_config().app.conversation_buffer_max_messages,
            erasure_state=erasure_state,
        )
        _enforce_registry_cap(keep=user_id)
    return reg[user_id]


def _maybe_cleanup() -> None:
    """Evict idle buffers at most hourly; cleanup had no caller before,
    so the registry (and every user's history) lived for the process life."""
    global _last_cleanup
    now = _SEALED_DATETIME.now(_SEALED_UTC)
    # Revalidate the stamp: a mutated naive datetime crashed every
    # boundary call on subtraction, and a future-dated one compared
    # "< 3600" forever, disabling idle cleanup for the process life
    # (2026-12-16). Only an aware stamp within the last hour (small
    # clock skew allowed, as _activity_stamp) skips the sweep.
    # Exact tz type only: a hostile tzinfo utcoffset() leaked
    # KeyboardInterrupt+secret on subtraction / forged freshness.
    if type(_last_cleanup) is _SEALED_DATETIME \
            and type(_last_cleanup.tzinfo) in _SEALED_TZ_TYPES \
            and -60 <= (now - _last_cleanup).total_seconds() < 3600:
        return
    _last_cleanup = now
    cleanup_inactive_buffers(_idle_evict_hours())


def _enforce_registry_cap(*, keep: str) -> None:
    """Bound the registry: evict least-recently-active buffers over cap."""
    reg = _registry()
    if reg is None:
        return
    while len(reg) > _max_buffers():
        oldest = min(
            (uid for uid in list(reg) if uid != keep),
            key=lambda uid: _activity_stamp(reg[uid]),
            default=None,
        )
        if oldest is None:
            break
        clear_user_buffer(oldest)
        # A dirty mutated key is refused by clear_user_buffer; pop it
        # directly or this loop would spin on it forever.
        reg.pop(oldest, None)


def _activity_stamp(buffer) -> float:
    if not _is_exact_buffer(buffer):
        return 0.0  # dirty/mutated registry value evicts first
    stamp = getattr(buffer, "last_activity", None)
    if type(stamp) is not _SEALED_DATETIME:
        # A datetime subclass timestamp() could forge freshness or
        # crash cleanup; exact type + unbound call only.
        return 0.0
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=_SEALED_UTC)
    elif type(stamp.tzinfo) not in _SEALED_TZ_TYPES:
        # Hostile tzinfo utcoffset() leaked/forged freshness.
        return 0.0
    try:
        ts = _SEALED_DATETIME.timestamp(stamp)
    except (OverflowError, OSError, ValueError):
        return 0.0
    if ts > _SEALED_DATETIME.now(_SEALED_UTC).timestamp() + 60:
        # A future-dated stamp (mutated +10 years) never aged, so idle
        # cleanup could never evict that user's history. Same-process
        # stamps cannot honestly be ahead of this clock; evict first.
        return 0.0
    return ts


def cleanup_inactive_buffers(max_age_hours: int = 24):
    """Remove conversation buffers older than max_age_hours."""
    if (type(max_age_hours) not in (int, float)
            or max_age_hours < 0
            or (type(max_age_hours) is float
                and not _SEALED_ISFINITE(max_age_hours))):
        # NaN used to compare False everywhere and silently clean
        # nothing; a huge int crashed math.isfinite's float
        # conversion (2026-12-16) although "keep everything" is a
        # legal bound and float-vs-int comparison handles it exactly.
        raise ValueError("max_age_hours must be a finite number >= 0")
    now = _SEALED_DATETIME.now(_SEALED_UTC).timestamp()
    to_remove = []

    reg = _registry()
    if reg is None:
        return 0
    for user_id, buffer in list(reg.items()):
        age_hours = (now - _activity_stamp(buffer)) / 3600
        if age_hours > max_age_hours:
            to_remove.append(user_id)

    removed = 0
    for user_id in to_remove:
        clear_user_buffer(user_id)
        # Dirty mutated keys are refused by clear_user_buffer; pop
        # directly and count only what actually left the registry.
        reg.pop(user_id, None)
        if user_id not in reg:
            removed += 1

    return removed


def clear_user_buffer(user_id: str) -> int:
    """Clear a user's process-local conversation buffer and return message count."""
    if not _is_clean_id(user_id):
        return 0  # erasure cleanup must not crash on a dirty/unhashable id
    # Erasure is twin-aware: clearing "l1" must not leave the "I1"
    # buffer (minted before this guard, or by mutation) alive
    # rendering as the same owner. Deleting is the fail-safe side.
    reg = _registry()
    if reg is None:
        return 0
    count = 0
    for key in _registry_twin_keys(user_id):
        buffer = reg.pop(key, None)
        if not _is_exact_buffer(buffer) \
                or type(getattr(buffer, "buffer", None)) is not _SEALED_DEQUE:
            continue  # mutated value: removed, erasure must not crash
        count += len(buffer.buffer)
        # Also empty detached references held by an in-flight local request.
        buffer.buffer.clear()
    return count
