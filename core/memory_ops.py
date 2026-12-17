"""High-level memory service built on one Graphiti ingest and retrieval contract."""

from __future__ import annotations

import asyncio
import logging
import math
import re
import unicodedata
from collections import deque
from datetime import datetime

from core.config import get_config
from typing import Any, Dict, List, Optional

from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_RRF
from graphiti_core.search.search_filters import ComparisonOperator, DateFilter, SearchFilters

from core.datetime_utils import dt_to_iso, normalize_dt
from core.driver_bounds import bounded_await
from core.erasure_guard import RAW_TEXT, admit_search_candidates, candidate_key
from core.graphrag_policy import apply_mode_weights, plan_retrieval
from core.recall_telemetry import record_recall
from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    safe_type_name,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    chat_user_segment,
    is_correction_text,
    is_mixed_script_identifier,
)
from core.types import ContextResult, SearchResult
from experience.writer import ingest_experience
from knowledge.ingest import (
    MEMORY_TYPES,
    _infer_memory_type,
    ingest_text_document,
    resolve_group_id,
)

logger = logging.getLogger(__name__)

def _real_isinstance(value: Any, types: Any) -> bool:
    """isinstance by real type only, never consulting ``__class__``.

    A hostile ``__class__`` property raising KeyboardInterrupt/
    SystemExit/custom BaseException escaped verbatim (with its
    message) through every raw isinstance site here (2026-12-17
    probe, 17/23), and ``__class__`` spoofs crashed base-class
    reads. Honest subclasses still pass and are read via the base
    class; spoofs attest nothing. Same guard as
    core.custom_entities/core.highlander_agent.
    """
    return issubclass(type(value), types)



def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, 15/15) escaped verbatim
    # with its message, turning a partial-scope result, a finished
    # search and a fail-closed telemetry note into the logger's own
    # exception. Same guard as core.llm/core.authorship/
    # core.datetime_utils. The logger call itself is sync with no
    # await point, so no genuine cancellation is swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001
        pass


_recent_memories: dict[str, deque] = {}
# Per-user deques are bounded, but the user map itself must be too:
# otherwise every distinct user_id leaks an entry for the process life.
_RECENT_USERS_MAX = 1000
# Bounds for hostile/broken graph results: iterating an endless bucket in
# a sync loop blocks the event loop, so no timeout can interrupt it, and
# one non-plain field used to crash the whole search in result copying.
_MAX_SCOPES = 16
_MAX_BUCKET_ITEMS = 2500
_MAX_CANDIDATES = 10_000  # matches the admission gate's own cap
_MAX_RAW_TEXT = 1_000_000  # freshness proof per field; longer = unprovable
# Total exact-text retention across candidates: per-field caps alone let
# 10k candidates retain ~10 GB of RAW_TEXT before admission. Beyond this
# budget a candidate is dropped and the result is flagged truncated,
# never silently retained or silently cut.
_MAX_RAW_TOTAL_CHARS = 8_000_000
_MAX_DISPLAY_TEXT = 8000
_MAX_LABEL_TEXT = 512  # kind/source/subject/object/relation display cap
_MAX_ID_RAW = 4096
_MAX_LABEL_RAW = 4096
_MAX_QUERY_RAW = 200_000
_INVISIBLE = {"Cc", "Cf", "Cs", "Zl", "Zp"}
# Blank-rendering glyphs whose category looks ordinary (So/Lo/Mn), plus
# private-use (Co) and noncharacter (Cn) code points: "velan\u2800" renders
# exactly as "velan" while partitioning memory separately, "chat_turn\u2800"
# evaded chat classification (assistant segment minting correction
# authority / a «Память» label), and invisible-only content attested as a
# phantom memory. Same set as core/config.py / core/erasure_guard.py.
# Mc viramas / musical stems are category Mc yet render as nothing on
# a Latin/Cyrillic base: «chat»+virama twinned a source label and
# «chat<virama>_turn» evaded the trust-marker canonicalisation below.
# Egyptian full/half blank (U+13441/U+13442, Lo) and musical null
# notehead (U+1D159, So) render as nothing too (probed 2026-12-16:
# "owner"+blank attested as an id, "chat"+blank as a source label).
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159") | MC_VIRAMA_GLYPHS
# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) render as nothing: same parallel twin.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))



def _is_blank_glyph(ch: str) -> bool:
    return ch in _BLANK_GLYPHS or unicodedata.category(ch) in {"Co", "Cn"}


def _has_visible(text: str) -> bool:
    """A visible L/N/So base exists (emoji counts, blank glyphs do not).

    A bare currency/math symbol («$», «+») is not a visible base, while
    $100 and ☀ stay legal.

    ``str.strip()`` is not this test: braille-blank/private-use/combining
    -only text survives strip() while rendering as nothing.
    """
    return any(
        (unicodedata.category(ch)[0] in "LN"
         or unicodedata.category(ch) == "So")
        and not _is_blank_glyph(ch)
        for ch in text
    )


def _plain(value: Any, max_raw: int) -> str | None:
    """Rebuild a str without subclass hooks (lying strip/len/eq/hash).

    Length is read through the base class first, so an oversized value
    is refused before any copy is made. A LyingStr("evil\\nuser") whose
    strip() returns "clean-user" must not become that other identity.
    """
    if not _real_isinstance(value, str) or str.__len__(value) > max_raw:
        return None
    return str.__getitem__(value, slice(None))


def _clean_id(value: Any, field: str) -> str:
    plain = _plain(value, _MAX_ID_RAW)
    if plain is None:
        raise ValueError(f"{field} must be a clean single-line id")
    # Refuse, never fold: NFKC-folding "ｏｗｎｅｒ" minted the real
    # owner's identity from a twin. Outer padding strip stays the
    # one documented cleaning (atomicity rule), and a single
    # internal space stays legal on this surface (search/cache);
    # the ingest boundary refuses space ids before any write, so
    # they can no longer orphan an episode in finalize.
    cleaned = plain.strip()
    if unicodedata.normalize("NFKC", cleaned) != cleaned:
        raise ValueError(f"{field} must be a clean single-line id")
    if (
        not cleaned
        or len(cleaned) > 512
        or not _has_visible(cleaned)
        or any(
            unicodedata.category(ch) in _INVISIBLE | {"Me"}
            or _is_blank_glyph(ch) or ch in _FORMAT_MN
            or 0xFE00 <= ord(ch) <= 0xFE0F
            or 0xE0100 <= ord(ch) <= 0xE01EF
            for ch in cleaned
        )
        or is_mixed_script_identifier(cleaned)
        # Path/bracket/box/colon twins (central registries, as
        # erasure/authorship/types): "personal\u2044x" rendered as
        # "personal/x" and minted a twin user/group partition
        # erasure calls inert; box/colon twins did the same beside
        # the receipt boundary that now refuses them (2026-12-16).
        or any(ch in "/\\[]"
               or ch in IDENTIFIER_COLON_LOOKALIKES
               or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
               or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
               for ch in cleaned)
    ):
        raise ValueError(f"{field} must be a clean single-line id")
    return cleaned


def _clean_label(value: Any, field: str) -> str:
    """Free label (source_description): bilingual ok, invisible not."""
    plain = _plain(value, _MAX_LABEL_RAW)
    if plain is None:
        raise ValueError(f"{field} must be a string")
    cleaned = unicodedata.normalize("NFKC", plain).strip()
    # Empty stays empty (caller decides), but an invisible-only label is
    # blank provenance attested as present, and a blank-glyph suffix
    # ("chat\u2800") is a look-alike of the real label.
    if any(
        unicodedata.category(ch) in _INVISIBLE or _is_blank_glyph(ch)
        or ch in _FORMAT_MN
        for ch in cleaned
    ) or (cleaned and not _has_visible(cleaned)):
        raise ValueError(f"{field} must be a single-line label")
    return cleaned


def _field_text(value: Any, *, cap: int = _MAX_DISPLAY_TEXT) -> str:
    """Plain display text from a graph row; anything else is empty.

    A non-str field (object with a huge/lying __str__) must neither be
    rendered nor crash the whole search; it simply carries no text.
    """
    plain = _plain(value, _MAX_RAW_TEXT)
    return plain[:cap] if plain is not None else ""


def _display(raw: str) -> str:
    """Displayed slice, or "" when it renders as nothing.

    RAW_TEXT keeps the exact stored text for the admission gate; only
    the attested/displayed field is blanked, never the freshness proof.
    """
    shown = raw[:_MAX_DISPLAY_TEXT]
    return shown if _has_visible(shown) else ""


def _display_cut(raw: str) -> bool:
    """True when the display cap shows only a prefix of the stored text.

    A cut item must say so (``text_truncated``) and flag the whole
    result partial: a silently shortened memory reads as the complete
    stored text, so a tail correction/negation past the cap would be
    attested absent (probed 2026-12-16). Exactly-at-cap stays complete.
    """
    return len(raw) > _MAX_DISPLAY_TEXT


def _label_cut(value: Any, cap: int = _MAX_LABEL_TEXT) -> bool:
    """True when the 512-char label cap hides part of a stored label.

    Kind/source/subject/object/relation were cut to a silent prefix
    (or blanked when the visible tail sat past the cap) with
    ``text_truncated``/``SearchResult.truncated`` still False, so a
    tail qualifier past 512 read as absent (probed 2026-12-16). A cut
    label must say so (``label_truncated``) and flag the whole result
    partial. Length is read through the base class: a str subclass
    lying in ``__len__`` cannot hide its tail, and an over-raw-cap
    value (>1M, shown empty) is a cut too. Exactly-at-cap is complete.
    """
    return _real_isinstance(value, str) and str.__len__(value) > cap


def _raw_text(value: Any) -> str | None:
    """Exact freshness-proof text, or None when it cannot be proven."""
    return _plain(value, _MAX_RAW_TEXT)


def _raw_or_empty(value: Any) -> str | None:
    return "" if value is None else _raw_text(value)


def _bounded_bucket(value: Any) -> list:
    """Snapshot at most _MAX_BUCKET_ITEMS rows from a list/tuple bucket.

    Base-class slicing ignores a subclass's lying __iter__; generators,
    strings and dicts are not result buckets and yield nothing instead
    of hanging or iterating characters/keys.
    """
    if _real_isinstance(value, list):
        return list.__getitem__(value, slice(_MAX_BUCKET_ITEMS))
    if _real_isinstance(value, tuple):
        return list(tuple.__getitem__(value, slice(_MAX_BUCKET_ITEMS)))
    return []


def _bucket_capped(value: Any) -> tuple[list, bool]:
    """Bounded bucket snapshot plus whether the cap actually cut rows:
    a silent 2500-row cut attested a complete search over a subset."""
    if _real_isinstance(value, list):
        return _bounded_bucket(value), list.__len__(value) > _MAX_BUCKET_ITEMS
    if _real_isinstance(value, tuple):
        return _bounded_bucket(value), tuple.__len__(value) > _MAX_BUCKET_ITEMS
    return [], False


def _validate_budget(limit_name: str, limit: Any, timeout_seconds: Any) -> None:
    """Reject budgets that would silently disable the deadline.

    NaN passes ``<= 0`` comparisons and inf means "no deadline" while
    looking bounded; bool/str are caller bugs, not budgets.
    """
    # Exact types: an int subclass with a lying __index__ (5 -> 10**9)
    # or a float subclass lying to isfinite is not a budget.
    if type(limit) is not int or not 1 <= limit <= 1_000_000:
        raise ValueError(f"{limit_name} must be an int >= 1")
    if timeout_seconds is not None and (
        type(timeout_seconds) not in (int, float)
        or not math.isfinite(timeout_seconds)
        or not 0 < timeout_seconds <= 3600
    ):
        raise ValueError("timeout_seconds must be a finite number > 0")


def clear_recent_memories(user_id: str) -> int:
    # Plain rebuild first: a str subclass whose __hash__ equals a
    # victim's and __eq__ always answers True would clear their cache.
    plain = _plain(user_id, _MAX_ID_RAW)
    if plain is None:
        return 0
    try:
        key = _clean_id(plain, "user_id")
    except ValueError:
        return 0
    memories = _recent_memories.pop(key, None)
    return len(memories) if memories is not None else 0


def _score(scores: list, index: int, default: float) -> float:
    # A NaN/inf/bool reranker score would poison ranking comparisons
    # (NaN sorts arbitrarily, inf always wins); fall back to default.
    # Exact numeric types only, clamped so later boosts (x1.3, +0.5)
    # cannot overflow a finite 1e308 into an always-winning inf.
    if index < len(scores):
        value = scores[index]
        if type(value) not in (int, float):
            return default
        number = float(value)
        if not math.isfinite(number):
            return default
        return max(-1000.0, min(1000.0, number))
    return default


def _safe_attr(item: Any, name: str) -> Any:
    """Graph-row field or None; a raising getter must not crash the
    whole search or leak the driver's raw error detail to the caller.
    One hostile row is dropped, honest rows still answer."""
    try:
        return getattr(item, name, None)
    except Exception:
        return None


def _identity(item: Any) -> str | None:
    """Missing/dirty source identity is not evidence; never fabricate.

    Stored identity is exact, unlike caller input: a padded or
    fullwidth/NFKC twin (``" u1 "``, ``"ｕ１"``) must not be
    canonicalised into the real ``u1`` and attested as that source.
    """
    return _stored_id(_safe_attr(item, "uuid"))


def _stored_id(value: Any) -> str | None:
    """Exact stored identity or None; blank-glyph twins are not sources."""
    plain = _plain(value, _MAX_ID_RAW)
    if (
        plain is None
        or not plain
        or len(plain) > 512
        or plain.strip() != plain
        # Slash/internal-space ids render here but the receipt
        # boundary refuses them (crash after recall telemetry, or a
        # count attesting a source the receipt cannot name): parity.
        or any(ch.isspace() or ch == "/" for ch in plain)
        or unicodedata.normalize("NFKC", plain) != plain
        or not _has_visible(plain)
        or any(
            unicodedata.category(ch) in _INVISIBLE | {"Mn", "Me"}
            or _is_blank_glyph(ch)
            or ch in "[]\\"
            or ch in IDENTIFIER_COLON_LOOKALIKES
            or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
            or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
            for ch in plain
        )
        or is_mixed_script_identifier(plain)
    ):
        return None
    return plain


def _in_scope(item: Any, scope: str) -> bool:
    """Exact plain group match; a missing/padded group is not minted
    into scope (a stored ``" knowledge "`` twin is not this scope)."""
    plain = _plain(_safe_attr(item, "group_id"), _MAX_ID_RAW)
    return plain is not None and plain == scope


def _canon_marker(value: Any) -> str:
    """Canonical form for trust markers (chat kind/source/name).

    Detection must fail safe: ``Chat_Turn``, ``" chat_turn "``, a
    variation-selector or fullwidth twin are still chat-derived, so
    the assistant segment cannot mint correction authority or a
    «Память» label by respelling its own kind.
    """
    # Padding must not evade at any length: refusing values over 512
    # let " " * 600 + "chat_turn" classify as non-chat (assistant
    # segment minting correction authority, probed 2026-12-16).
    # Whitespace strip is C-speed; the per-char invisible filter
    # below then only runs on the stripped core, and a core still
    # over 512 after invisible removal is a non-marker by length.
    if not _real_isinstance(value, str):
        return ""
    plain = _plain(value, _MAX_RAW_TEXT)
    if plain is None:
        return "chat_turn"  # unprovable size: fail safe, never «Память»
    folded = unicodedata.normalize("NFKC", plain).strip().casefold()
    if len(folded) > 512:
        folded = "".join(
            ch for ch in folded
            if unicodedata.category(ch) not in _INVISIBLE | {"Mn", "Me"}
            and not _is_blank_glyph(ch)
        )
        folded = re.sub(r"(?:[^\w]|_)+", "_", folded)
        folded = folded.strip("_")
        if len(folded) > 512:
            return folded[:512]  # long non-marker; equality-safe
    # Blank glyphs too: "chat_turn\u2800" / "cha\u2800t" render as the
    # chat marker and must classify as chat, never evade it.
    folded = "".join(
        ch for ch in folded
        if unicodedata.category(ch) not in _INVISIBLE | {"Mn", "Me"}
        and not _is_blank_glyph(ch)
    )
    # Separator and homoglyph respellings are the same marker:
    # "chat turn" / "chat-turn" / "chat.turn" / "chat__turn" and
    # "chаt_turn" (Cyrillic а) minted correction authority for the
    # assistant segment (2026-12-16).
    # Strong cross-script glyph twins fold for markers only
    # (Armenian հ/օ/ս, Coptic ⲁ/ⲥ/ⲟ, script ɡ, palochka ӏ,
    # Cyrillic м/т, Greek μ/ς/ϲ -- Страж probe 2026-12-16); the
    # shared identity skeleton for scopes/merge folds the same
    # rare glyphs since the registry expansion (2026-12-16).
    # Small-caps and Cherokee lookalikes too (ᴄʜᴀᴛ_ᴛᴜʀɴ, ᏟᎻᎪᎢ
    # evaded classification, probed 2026-12-16 20:28); marker-only.
    folded = folded.translate(str.maketrans(
        "аеорсхуіјѕһԁ" "հօսⲁⲥⲟɡӏıμςϲмтɑ"
        "ᴀʙᴄᴅᴇꜰɢʜɪᴊᴋʟᴍɴᴏᴘʀꜱᴛᴜᴠᴡʏᴢ"
        "ᎪᏟᎻᎢᏬᏒᏁᏚᎷᎩᏝᎾᏀ",
        "aeopcxyijshd" "houacogliuccmta"
        "abcdefghijklmnoprstuvwyz"
        "achturnsmylog"))
    # Any separator run is one separator: "chat:turn", "chat|turn",
    # "chat—turn", U+2010 hyphen twins and mixed "chat_-turn" runs
    # evaded classification when only - . / space folded, and the
    # old _+-first order turned "_ " into "__" (Страж 2026-12-16).
    folded = re.sub(r"(?:[^\w]|_)+", "_", folded).strip("_")
    # Greek / same-script respellings are the same marker too:
    # "chαt_turn" (alpha), "chaτ_turn" (tau) and "chat_l0g" /
    # "chat_1og" / "chat_Iog" evaded chat classification while the
    # Cyrillic twin was already folded (probed 2026-12-16).  Compare
    # skeletons against the known chat markers only, so honest
    # non-chat markers ("knowledge", "version1") stay verbatim.
    # Separator-free respellings too: "chatturn" / "chatTurn" /
    # "chat\tturn" (tab is invisible-filtered above) are chat-derived.
    bare = _identity_key(folded.replace("_", ""))
    for marker in ("chat", "chat_turn", "chat_summary", "chat_log"):
        if bare == _identity_key(marker.replace("_", "")):
            return marker
    return folded


def _one_line(text: str) -> str:
    """Rendered context fields stay on their own line: embedded
    newlines in episode content / entity names forged extra
    «- Память:» / «- Обновление:» lines and headings inside both
    the context text and the evidence text (2026-12-16)."""
    return " ".join(text.split())


def _first_text(item: Any, names: tuple[str, ...], *, cap: int = 512) -> str | None:
    """First non-blank plain text field, without bool() on hostile
    values (a raising __bool__ in an ``or`` chain crashed search)."""
    return _first_label(item, names, cap=cap)[0]


def _first_label(
    item: Any, names: tuple[str, ...], *, cap: int = _MAX_LABEL_TEXT
) -> tuple[str | None, bool]:
    """First non-blank label field plus whether the cap cut anything.

    The cut flag covers the chosen field's own tail past the cap and
    an earlier field discarded because its visible tail sat past the
    cap (blank-padded subject hiding the real name, fallback shown):
    either way part of a stored label is not shown and must not pass
    silently. A short blank/invisible field skipped for an honest
    fallback is not a cut, and fields after the chosen one are
    irrelevant fallbacks, never examined.
    """
    cut = False
    for name in names:
        raw = _safe_attr(item, name)
        text = _field_text(raw, cap=cap)
        # Invisible-only subject must not block the real fallback field
        # or attest a relation endpoint that renders as nothing.
        if _has_visible(text):
            return text, cut or _label_cut(raw, cap)
        cut = cut or _label_cut(raw, cap)
    return None, cut


# Visual-twin identity for merge/dedupe only (same registries as
# Observer/access_gate/config/gateway, probed 2026-12-16): stored
# uuids "l1"/"I1", "O0"/"00", "ace"/all-Cyrillic "асе" merged under
# exact keys, so one source was attested twice as two independent
# memories.  S/5, Z/2, B/8, rn/m, cl/d stay distinct; the stored
# spelling is kept verbatim, only the merge key folds.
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


def _identity_key(value: str) -> str:
    return unicodedata.normalize("NFKC", value.translate(_IDENTITY_SKELETON_UPPER)) \
        .translate(_IDENTITY_SKELETON_UPPER).casefold() \
        .translate(_IDENTITY_SKELETON).translate(_IDENTITY_SAME_SCRIPT)


def _merge_best(target: dict[str, dict], item: dict, scope: str) -> None:
    if item.get("group_id") != scope:
        return
    key = _identity_key(item["uuid"])
    current = target.get(key)
    if current is None or item.get("score", 0.0) > current.get("score", 0.0):
        target[key] = item


class MemoryOps:
    """Single memory service for ingestion, scoped search, and context building."""

    def __init__(self, graphiti, user_id: str):
        if graphiti is None:
            raise ValueError("graphiti is required")
        self.graphiti = graphiti
        self.user_id = _clean_id(user_id, "user_id")

    def _checked_user_id(self) -> str:
        """Re-validate identity at use: mutating ``ops.user_id`` after
        construction (dirty, padded or fullwidth twin of a victim)
        must not write/read/cache under that other identity. The
        stored value was canonical at init, so it must still be exact."""
        plain = _plain(self.user_id, _MAX_ID_RAW)
        if plain is None or _clean_id(plain, "user_id") != plain:
            raise ValueError("user_id must be a clean single-line id")
        return plain

    async def ingest_pipeline(
        self,
        text: str,
        *,
        source_description: str = "ingest_pipeline",
        memory_type: str = "knowledge",
        group_id: Optional[str] = None,
        origin_class: Optional[str] = None,
        read_receipt: Any = None,
    ) -> Dict[str, Any]:
        """Delegate to the canonical Graphiti-native ingestion path."""
        user_id = self._checked_user_id()
        plain_text = _plain(text, 16_000_000)
        if plain_text is None or not _has_visible(plain_text[:_MAX_RAW_TEXT]):
            raise ValueError("text must be a non-empty string")
        source = _clean_label(source_description, "source_description")
        plain_type = _plain(memory_type, _MAX_ID_RAW)
        if plain_type is None:
            raise ValueError("memory_type must be a string")
        target_group = (
            _clean_id(group_id, "group_id")
            if group_id is not None
            else _clean_id(resolve_group_id(plain_type), "group_id")
        )
        return await ingest_text_document(
            self.graphiti,
            plain_text,
            source_description=source,
            user_id=user_id,
            group_id=target_group,
            origin_class=origin_class,
            **({} if read_receipt is None else {"read_receipt": read_receipt}),
        )

    async def remember_text(
        self,
        text: str,
        *,
        memory_type: Optional[str] = None,
        source_description: Optional[str] = None,
        origin_class: Optional[str] = None,
        read_receipt: Any = None,
    ) -> Dict[str, Any]:
        user_id = self._checked_user_id()
        plain_text = _plain(text, 16_000_000)
        if plain_text is None:
            raise ValueError("text must be a string")
        plain_type = _plain(memory_type, _MAX_ID_RAW) if memory_type is not None else None
        if memory_type is not None and plain_type is None:
            raise ValueError("memory_type must be a string")
        source = (
            _clean_label(source_description, "source_description")
            if source_description is not None
            else None
        )
        cleaned = plain_text.strip()
        if not _has_visible(cleaned[:_MAX_RAW_TEXT]):
            raise ValueError("text is empty")

        routed_type = plain_type or _infer_memory_type(cleaned, source or "")
        if routed_type not in MEMORY_TYPES:
            raise ValueError(f"invalid memory_type: {routed_type!r}")

        result = await self.ingest_pipeline(
            cleaned,
            source_description=source or "memory_ops",
            memory_type=routed_type,
            origin_class=origin_class,
            **({} if read_receipt is None else {"read_receipt": read_receipt}),
        )
        # Base-class get: a dict subclass must not forge "complete" and
        # poison the recent cache with a write that never landed.
        completeness = dict.get(result, "completeness") if _real_isinstance(result, dict) else None
        if completeness == "complete":
            max_size = get_config().app.recent_memories_max_size
            if type(max_size) is int and max_size > 0:
                max_size = min(max_size, 10_000)
                if user_id not in _recent_memories and len(_recent_memories) >= _RECENT_USERS_MAX:
                    _recent_memories.pop(next(iter(_recent_memories)), None)
                memories = _recent_memories.get(user_id)
                if memories is None or memories.maxlen != max_size:
                    kept = list(memories)[-max_size:] if memories else []
                    memories = deque(kept, maxlen=max_size)
                    _recent_memories[user_id] = memories
                # Bounded copy: the cache is a recent window, not an
                # unbounded second store of whole documents.
                memories.append({"text": cleaned[:_MAX_DISPLAY_TEXT], "text_truncated": _display_cut(cleaned), "memory_type": routed_type, "source_description": source, "timestamp": datetime.now().isoformat()})
        return result

    async def remember_experience(
        self,
        experience_data: Dict[str, Any],
        source_description: Optional[str] = None,
    ) -> Dict[str, Any]:
        from experience.models import ExperienceIngestRequest

        self._checked_user_id()
        if source_description is not None:
            _clean_label(source_description, "source_description")
            # The experience schema has no source field; silently
            # dropping provenance the caller supplied is not honest.
            raise ValueError("source_description is not supported for experience")
        if _real_isinstance(experience_data, dict):
            # Base-class snapshot: a dict subclass's lying items()/keys
            # must not smuggle fields past the strict model.
            items = list(dict.items(experience_data))
            if len(items) > 64 or any(
                _plain(key, 128) is None for key, _ in items
            ):
                raise ValueError("experience_data must be a plain mapping")
            request = ExperienceIngestRequest(
                **{_plain(key, 128): value for key, value in items}
            )
        elif _real_isinstance(experience_data, ExperienceIngestRequest):
            request = experience_data
        else:
            raise TypeError("experience_data must be a dict or ExperienceIngestRequest")
        return await ingest_experience(self.graphiti, request)

    def _resolve_scopes(self, scopes: Optional[List[str]]) -> list[str]:
        # A bare string is one scope name, not an iterable of scopes:
        # iterating it would search namespaces "p", "e", "r", ...
        if scopes is not None and not _real_isinstance(scopes, (list, tuple)):
            raise ValueError("scopes must be a list of scope names")
        # Base-class snapshot + count cap: a lying/endless scope list
        # must not fan out into thousands of concurrent graph searches.
        requested = (
            ["personal", "project", "knowledge", "experience"]
            if scopes is None
            else _bounded_bucket(scopes)
        )
        if scopes is not None and (
            (_real_isinstance(scopes, list) and list.__len__(scopes) > _MAX_SCOPES)
            or (_real_isinstance(scopes, tuple) and tuple.__len__(scopes) > _MAX_SCOPES)
        ):
            raise ValueError("too many scopes")
        if not requested:
            raise ValueError("explicit empty scopes are not allowed")
        resolved = []
        seen: dict[str, str] = {}
        for raw_scope in requested:
            scope = _clean_id(raw_scope, "scope")
            group_id = (
                _clean_id(resolve_group_id(scope), "group_id")
                if scope in MEMORY_TYPES
                else scope
            )
            # Visual-twin scopes in one request ("l1"/"I1", "O0"/"00",
            # all-Cyrillic beside Latin, case twins) fan one search
            # into namespaces nobody can tell apart in logs or UI --
            # the collision config group ids already refuse (probed
            # 2026-12-16).  Fail closed rather than silently searching
            # only the first twin; exact duplicates still dedupe and
            # a single twin-shaped scope stays legal.
            key = _identity_key(group_id)
            if key in seen:
                if seen[key] != group_id:
                    raise ValueError(
                        "scopes contain visual-twin namespaces "
                        "that must differ")
                continue
            seen[key] = group_id
            resolved.append(group_id)
        return resolved

    @staticmethod
    def _temporal_filter(as_of: Optional[datetime]) -> SearchFilters:
        if as_of is None:
            return SearchFilters(
                invalid_at=[[
                    DateFilter(date=None, comparison_operator=ComparisonOperator.is_null)
                ]]
            )
        return SearchFilters(
            valid_at=[[
                DateFilter(date=as_of, comparison_operator=ComparisonOperator.less_than_equal)
            ]],
            invalid_at=[
                [DateFilter(date=None, comparison_operator=ComparisonOperator.is_null)],
                [DateFilter(date=as_of, comparison_operator=ComparisonOperator.greater_than)],
            ],
        )

    async def _search_scope(self, query: str, scope: str, search_filter: SearchFilters):
        return await self.graphiti.search_(
            query=query,
            config=COMBINED_HYBRID_SEARCH_RRF,
            group_ids=[scope],
            search_filter=search_filter,
        )

    async def search_memory(
        self,
        query: str,
        *,
        scopes: Optional[List[str]] = None,
        limit: int = 10,
        include_episodes: bool = True,
        include_entities: bool = True,
        as_of: Optional[datetime] = None,
        retrieval_mode: str = "auto",
        timeout_seconds: Optional[float] = None,
    ) -> SearchResult:
        """Search each namespace independently, merge, then apply read-side intent.

        ``timeout_seconds`` is a total graph-work budget: each scope gets at
        most 80% of it, so one slow scope lands in ``failed_scopes`` instead
        of cancelling the scopes that already answered; the erasure
        admission check keeps the remaining budget and is never skipped —
        if it cannot finish in time this raises ``TimeoutError`` rather
        than returning unadmitted candidates.

        Cross-namespace retrieval does not create or traverse SAME_AS bridges.
        Each Graphiti call is explicitly bound to one group_id. GraphRAG-inspired
        LOCAL/GLOBAL/DRIFT behavior is applied only after this canonical search;
        it never creates a second retrieval or persistence authority.
        """
        self._checked_user_id()
        _validate_budget("limit", limit, timeout_seconds)
        if not _real_isinstance(include_episodes, bool) or not _real_isinstance(include_entities, bool):
            raise ValueError("include_episodes/include_entities must be bool")
        if as_of is not None:
            if not _real_isinstance(as_of, datetime):
                raise ValueError("as_of must be a datetime")
            # Rebuild plain aware UTC: a datetime subclass with a lying
            # tzinfo must not shift the temporal boundary downstream.
            as_of = normalize_dt(as_of)
            if as_of is None:
                raise ValueError("as_of must be a datetime")
        deadline = (
            asyncio.get_running_loop().time() + timeout_seconds
            if timeout_seconds is not None else None
        )
        plain_query = _plain(query, _MAX_QUERY_RAW)
        if plain_query is None:
            raise ValueError("query must be a string")
        query = plain_query.strip()
        if not _has_visible(query):
            return SearchResult()
        if _real_isinstance(retrieval_mode, str):
            plain_mode = _plain(retrieval_mode, 128)
            if plain_mode is None:
                raise ValueError("retrieval_mode must be a string")
            retrieval_mode = plain_mode

        plan = plan_retrieval(query, retrieval_mode)
        resolved_scopes = self._resolve_scopes(scopes)
        temporal_filter = self._temporal_filter(as_of)

        async def search_one(scope: str):
            if deadline is None:
                return await self._search_scope(query, scope, temporal_filter)
            # Reserve the tail of the budget for admission; a scope that
            # overruns is a failed scope, not a veto over the fast ones.
            scope_budget = (deadline - asyncio.get_running_loop().time()) * 0.8
            if scope_budget <= 0:
                raise TimeoutError("memory retrieval scope budget exhausted")
            # bounded_await, not wait_for (2026-12-16 probe): a scope
            # swallowing CancelledError attested a forged result as a
            # successful scope instead of a failed one.
            return await bounded_await(
                self._search_scope(query, scope, temporal_filter), scope_budget
            )

        raw_results = await asyncio.gather(
            *(search_one(scope) for scope in resolved_scopes),
            return_exceptions=True,
        )

        failed_scopes = [
            scope
            for scope, result in zip(resolved_scopes, raw_results)
            if _real_isinstance(result, Exception)
        ]
        if resolved_scopes and len(failed_scopes) == len(resolved_scopes):
            if all(_real_isinstance(result, (TimeoutError, asyncio.TimeoutError)) for result in raw_results):
                raise TimeoutError(
                    "memory retrieval timed out for all requested scopes: "
                    + ", ".join(failed_scopes)
                )
            raise RuntimeError(
                "memory retrieval failed for all requested scopes: "
                + ", ".join(failed_scopes)
            )

        episodes: dict[str, dict] = {}
        entities: dict[str, dict] = {}
        edges: dict[str, dict] = {}
        communities: dict[str, dict] = {}
        processed = 0  # global row budget across scopes/buckets
        truncated = False  # any cap below cuts rows: result is a subset
        raw_total = 0  # exact-text chars retained across candidates

        def merge_capped(target: dict[str, dict], item: dict, scope: str) -> None:
            nonlocal truncated, raw_total
            raw_chars = sum(len(part) for part in item.get(RAW_TEXT, []))
            if raw_total + raw_chars > _MAX_RAW_TOTAL_CHARS:
                truncated = True
                return  # dropped explicitly, raw text not retained
            raw_total += raw_chars
            _merge_best(target, item, scope)

        for scope, result in zip(resolved_scopes, raw_results):
            if _real_isinstance(result, Exception):
                _safe_log("warning", "Search failed for scope=%s: %s", scope, safe_type_name(result))
                continue
            if processed >= _MAX_CANDIDATES:
                truncated = True
                break

            if include_episodes:
                episode_scores = _bounded_bucket(
                    _safe_attr(result, "episode_reranker_scores"))
                episode_rows, capped = _bucket_capped(_safe_attr(result, "episodes"))
                truncated = truncated or capped
                for index, episode in enumerate(episode_rows):
                    processed += 1
                    if processed > _MAX_CANDIDATES:
                        truncated = True
                        break
                    source_uuid = _identity(episode)
                    if source_uuid is None or not _in_scope(episode, scope):
                        continue
                    # Visible in the displayed slice, not merely
                    # strip()-nonempty: invisible-only content is a
                    # phantom memory and must not block the summary.
                    content = _raw_text(_safe_attr(episode, "content"))
                    if content is None or not _has_visible(
                            content[:_MAX_DISPLAY_TEXT]):
                        content = _raw_text(_safe_attr(episode, "summary"))
                    if content is None or not _has_visible(
                            content[:_MAX_DISPLAY_TEXT]):
                        continue
                    # Raw labels captured once: a getter returning a
                    # different value per access must not let the cut
                    # check and the shown prefix disagree.
                    raw_kind = _safe_attr(episode, "episode_kind")
                    raw_source = _safe_attr(episode, "source_description")
                    episode_kind = _field_text(raw_kind, cap=_MAX_LABEL_TEXT)
                    source_description = _field_text(
                        raw_source, cap=_MAX_LABEL_TEXT)
                    score = _score(episode_scores, index, 0.6)
                    raw_ep_name = _plain(
                        _safe_attr(episode, "name"), _MAX_RAW_TEXT) or ""
                    ep_name = raw_ep_name[:_MAX_DISPLAY_TEXT]
                    # Chat-derived: kind, source, or (Graphiti shape, where
                    # episode_kind is not exposed) the episode name.
                    # Markers are canonicalised for detection: a case/
                    # padded/VS/fullwidth respelling is still chat, and
                    # the emitted kind is canonical so context building
                    # cannot disagree with this classification.
                    # Markers read the raw stored values, not the
                    # 512-char display cut: padding before the marker
                    # used to fall in the cut and evade chat
                    # classification (probed 2026-12-16).
                    kind_marker = _canon_marker(raw_kind)
                    source_marker = _canon_marker(raw_source)
                    name_marker = _canon_marker(raw_ep_name)
                    if kind_marker in ("chat_turn", "chat_summary"):
                        episode_kind = kind_marker
                    elif not _has_visible(episode_kind):
                        episode_kind = ""
                    if not _has_visible(source_description):
                        source_description = ""
                    if not _has_visible(ep_name):
                        ep_name = ""
                    chat_derived = (
                        kind_marker in ("chat_turn", "chat_summary", "chat_log")
                        or source_marker in ("chat", "chat_log",
                                             "chat_turn", "chat_summary")
                        or name_marker in ("chat_turn", "chat_summary",
                                           "chat_log")
                    )
                    if kind_marker == "chat_turn" or source_marker in (
                            "chat", "chat_log"):
                        score *= 0.3
                    if kind_marker == "chat_summary":
                        score *= 1.3
                    if chat_derived:
                        # Only the user segment can grant correction
                        # authority; the assistant segment must not mint
                        # an authoritative «Обновление» for its own claim.
                        segment = chat_user_segment(content[:_MAX_DISPLAY_TEXT])
                        correction = bool(segment) and is_correction_text(segment)
                    else:
                        correction = is_correction_text(content[:_MAX_DISPLAY_TEXT])
                    if correction:
                        score += 0.5
                    created = normalize_dt(_safe_attr(episode, "created_at"))
                    text_cut = _display_cut(content) or _display_cut(raw_ep_name)
                    # Label cap: a canonical chat kind is emitted whole
                    # (meaning preserved, like a short respelling), any
                    # other over-cap kind/source shows only a prefix
                    # (or nothing, visible tail past the cap) — flag it.
                    label_cut = (
                        _label_cut(raw_source)
                        or (_label_cut(raw_kind) and kind_marker not in (
                            "chat_turn", "chat_summary"))
                    )
                    truncated = truncated or text_cut or label_cut
                    item = {
                        "uuid": source_uuid,
                        "content": content[:_MAX_DISPLAY_TEXT],
                        "text_truncated": text_cut,
                        "label_truncated": label_cut,
                        "name": ep_name or "Episode",
                        "score": score,
                        "type": "episode",
                        "group_id": scope,
                        "is_correction": correction,
                        "chat_derived": chat_derived,
                        "episode_kind": episode_kind,
                        "source_description": source_description,
                        "created_at": dt_to_iso(created),
                        RAW_TEXT: [content, ""],  # exact, before display cut
                    }
                    merge_capped(episodes, item, scope)

            if include_entities:
                node_scores = _bounded_bucket(
                    _safe_attr(result, "node_reranker_scores"))
                node_rows, capped = _bucket_capped(_safe_attr(result, "nodes"))
                truncated = truncated or capped
                for index, node in enumerate(node_rows):
                    processed += 1
                    if processed > _MAX_CANDIDATES:
                        truncated = True
                        break
                    source_uuid = _identity(node)
                    if source_uuid is None or not _in_scope(node, scope):
                        continue
                    raw_name = _raw_or_empty(_safe_attr(node, "name"))
                    raw_summary = _raw_or_empty(_safe_attr(node, "summary"))
                    if raw_name is None or raw_summary is None:
                        continue  # freshness unprovable at this size/type
                    if not _display(raw_name) and not _display(raw_summary):
                        continue  # an empty/invisible row attests no entity
                    text_cut = _display_cut(raw_name) or _display_cut(raw_summary)
                    truncated = truncated or text_cut
                    item = {
                        "uuid": source_uuid,
                        "name": _display(raw_name),
                        "summary": _display(raw_summary),
                        "text_truncated": text_cut,
                        "label_truncated": False,  # no 512 label cap here
                        "score": _score(node_scores, index, 0.7),
                        "type": "entity",
                        "group_id": scope,
                        "primary_source": False,  # admission stamps lineage
                    }
                    item[RAW_TEXT] = [raw_name, raw_summary]
                    merge_capped(entities, item, scope)

            edge_scores = _bounded_bucket(
                _safe_attr(result, "edge_reranker_scores"))
            edge_rows, capped = _bucket_capped(_safe_attr(result, "edges"))
            truncated = truncated or capped
            for index, edge in enumerate(edge_rows):
                processed += 1
                if processed > _MAX_CANDIDATES:
                    truncated = True
                    break
                source_uuid = _identity(edge)
                if source_uuid is None or not _in_scope(edge, scope):
                    continue
                raw_fact = _raw_or_empty(_safe_attr(edge, "fact"))
                raw_name = _raw_text(_safe_attr(edge, "name"))
                if raw_fact is None or (_safe_attr(edge, "name") is not None
                                        and raw_name is None):
                    continue
                subject, subject_cut = _first_label(
                    edge, ("subject", "source_name"))
                target, target_cut = _first_label(
                    edge, ("object", "target_name"))
                relation, relation_cut = _first_label(
                    edge, ("relationship_type", "type", "rel_type"))
                if not _display(raw_fact) and not (subject and target and relation):
                    continue  # an empty/invisible row attests no relation
                text_cut = _display_cut(raw_fact) or _display_cut(raw_name or "")
                label_cut = subject_cut or target_cut or relation_cut
                truncated = truncated or text_cut or label_cut
                item = {
                    "uuid": source_uuid,
                    "fact": _display(raw_fact),
                    "text_truncated": text_cut,
                    "label_truncated": label_cut,
                    "subject": subject,
                    "object": target,
                    "relationship_type": relation,
                    "name": _display(raw_name) if raw_name else None,
                    "score": _score(edge_scores, index, 0.5),
                    "type": "edge",
                    "group_id": scope,
                    "primary_source": False,  # admission stamps lineage
                }
                item[RAW_TEXT] = [raw_fact, raw_name or ""]
                merge_capped(edges, item, scope)

            community_scores = _bounded_bucket(
                _safe_attr(result, "community_reranker_scores"))
            community_rows, capped = _bucket_capped(
                _safe_attr(result, "communities"))
            truncated = truncated or capped
            for index, community in enumerate(community_rows):
                processed += 1
                if processed > _MAX_CANDIDATES:
                    truncated = True
                    break
                source_uuid = _identity(community)
                if source_uuid is None or not _in_scope(community, scope):
                    continue
                raw_name = _raw_or_empty(_safe_attr(community, "name"))
                raw_summary = _raw_or_empty(_safe_attr(community, "summary"))
                if raw_name is None or raw_summary is None:
                    continue
                if not _display(raw_name) and not _display(raw_summary):
                    continue  # an empty/invisible row attests no community
                text_cut = _display_cut(raw_name) or _display_cut(raw_summary)
                truncated = truncated or text_cut
                item = {
                    "uuid": source_uuid,
                    "name": _display(raw_name),
                    "summary": _display(raw_summary),
                    "text_truncated": text_cut,
                    "label_truncated": False,  # no 512 label cap here
                    "score": _score(community_scores, index, 0.4),
                    "type": "community",
                    "group_id": scope,
                    "primary_source": False,  # admission stamps lineage
                }
                item[RAW_TEXT] = [raw_name, raw_summary]
                merge_capped(communities, item, scope)

        candidates = [item for bucket in (episodes, entities, edges, communities)
                      for item in bucket.values()]
        if deadline is None:
            admitted = await admit_search_candidates(self.graphiti, candidates)
        else:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError("memory admission exceeded the retrieval budget")
            # Admission is the erasure/freshness gate: bounded, never skipped.
            try:
                # bounded_await, not wait_for (2026-12-16 probe): an
                # admission call swallowing CancelledError attested a
                # forged/late admission past the budget -- erased or
                # stale candidates could pass the freshness gate.
                admitted = await bounded_await(
                    admit_search_candidates(self.graphiti, candidates), remaining
                )
            except (TimeoutError, asyncio.TimeoutError) as exc:
                raise TimeoutError(
                    "memory admission exceeded the retrieval budget") from exc

        # Freshness proof has served its purpose: drop exact raw text
        # from every candidate now instead of retaining it through
        # ranking/mode weights (and in any captured candidate dict).
        for item in candidates:
            item.pop(RAW_TEXT, None)

        def ranked(values: dict[str, dict]) -> list[dict]:
            return sorted(
                ({k: v for k, v in item.items() if k != RAW_TEXT}      # internal; never part of a result
                 for item in values.values() if candidate_key(item) in admitted),
                key=lambda item: item.get("score", 0.0),
                reverse=True,
            )[:limit]

        result = SearchResult(
            episodes=ranked(episodes),
            entities=ranked(entities),
            edges=ranked(edges),
            communities=ranked(communities),
            failed_scopes=failed_scopes,
            truncated=truncated,
        )
        result.total_episodes = len(result.episodes)
        result.total_entities = len(result.entities)
        result.total_edges = len(result.edges)
        result.total_communities = len(result.communities)
        apply_mode_weights(result, plan)
        _safe_log(
            "debug",
            "GraphRAG retrieval mode applied",
            extra={
                "requested_mode": plan.requested_mode.value,
                "effective_mode": plan.effective_mode.value,
                "reason": plan.reason,
                "scopes": resolved_scopes,
                "failed_scopes": failed_scopes,
            },
        )
        return result

    async def build_context_for_query(
        self,
        query: str,
        *,
        scopes: Optional[List[str]] = None,
        max_tokens: int = 4000,
        include_episodes: bool = True,
        include_entities: bool = True,
        as_of: Optional[datetime] = None,
        retrieval_mode: str = "auto",
        timeout_seconds: Optional[float] = None,
    ) -> ContextResult:
        _validate_budget("max_tokens", max_tokens, timeout_seconds)
        deadline = (
            asyncio.get_running_loop().time() + timeout_seconds
            if timeout_seconds is not None else None
        )

        result = await self.search_memory(
            query,
            scopes=scopes,
            limit=10,
            include_episodes=include_episodes,
            include_entities=include_entities,
            as_of=as_of,
            retrieval_mode=retrieval_mode,
            # Keep a tail for rendering + telemetry so a slow telemetry
            # write cannot cancel a context that is already built.
            timeout_seconds=(
                max(0.001, timeout_seconds * 0.9) if timeout_seconds is not None else None
            ),
        )

        rows: dict[str, list[tuple[str, str, str | None]]] = {
            "episodes": [],
            "entities": [],
            "edges": [],
            "communities": [],
        }
        # Per-line render caps (600/300/200/240) cut labels/text to a
        # prefix, and per-section row caps (4/5/8/3) drop renderable
        # rows: both must flag the context partial, never render a
        # shortened label or a capped row set as the whole match.
        render_cut = False

        def _cut(text: str, cap: int) -> bool:
            return len(_one_line(text)) > cap

        for episode in result.episodes:
            # Canonical markers again at render: classification and
            # labelling must agree even if a kind/source/name arrives
            # respelled (case/padded/VS/fullwidth twin of chat).
            kind = _canon_marker(episode.get("episode_kind", ""))
            if kind == "chat_turn" and not episode.get("is_correction", False):
                continue
            content = _field_text(episode.get("content")).strip()
            source_id = _stored_id(episode.get("uuid"))
            if not _has_visible(content[:600]) or not source_id:
                render_cut = render_cut or _cut(content, 600)
                continue
            chat_derived = bool(episode.get("chat_derived")) or kind in (
                "chat_turn", "chat_summary", "chat_log") or _canon_marker(
                episode.get("source_description")) in (
                "chat", "chat_log", "chat_turn", "chat_summary"
            ) or _canon_marker(
                episode.get("name")) in ("chat_turn", "chat_summary",
                                         "chat_log")
            if episode.get("is_correction"):
                label = "Обновление"
            elif chat_derived:
                # Continuity, not fact: prior assistant replies and chat
                # summaries are unverified discussion, never «Память».
                label = "Предыдущие обсуждения (не проверено)"
            else:
                label = "Память"
            line = f"- {label}: {_one_line(content)[:600]}"
            render_cut = render_cut or _cut(content, 600)
            if not chat_derived:
                evidence = line
            elif episode.get("is_correction"):
                segment = chat_user_segment(content)
                evidence = f"- Обновление: {_one_line(segment)[:600]}" if segment else None
                render_cut = render_cut or bool(segment and _cut(segment, 600))
            else:
                evidence = None
            if len(rows["episodes"]) >= 4:
                # Row cap dropped a renderable episode: partial, never
                # attest the 4 shown as all that matched.
                render_cut = True
                break
            rows["episodes"].append((line, source_id, evidence))

        # Derived objects (entity/edge/community) are extractions, not
        # primary sources. They stay visible for navigation, but only a
        # primary_source stamp from the admission gate (lineage to a
        # visible non-chat episode) makes them verifier evidence; without
        # it they are labelled unverified and excluded from evidence_text,
        # so a claim extracted from a prior chat turn cannot confirm
        # itself. Exact True only: truthy forgeries do not pass.
        def _derived(line: str, item: dict) -> tuple[str, str | None]:
            if item.get("primary_source") is True:
                return line, line
            return line + " (не проверено)", None

        for entity in result.entities:
            name = _field_text(entity.get("name")).strip()
            source_id = _stored_id(entity.get("uuid"))
            if not _has_visible(name[:300]) or not source_id:
                render_cut = render_cut or _cut(name, 300)
                continue
            summary = _field_text(entity.get("summary")).strip()
            render_cut = render_cut or _cut(name, 300) or _cut(summary, 300)
            if not _has_visible(summary[:300]):
                summary = ""
            line = f"- {_one_line(name)[:300]}" + (f": {_one_line(summary)[:300]}" if summary else "")
            if len(rows["entities"]) >= 5:
                render_cut = True
                break
            line, evidence = _derived(line, entity)
            rows["entities"].append((line, source_id, evidence))

        for edge in result.edges:
            source_id = _stored_id(edge.get("uuid"))
            if not source_id:
                continue
            subject = _field_text(edge.get("subject"), cap=_MAX_LABEL_TEXT)
            target = _field_text(edge.get("object"), cap=_MAX_LABEL_TEXT)
            relation = _field_text(
                edge.get("relationship_type"), cap=_MAX_LABEL_TEXT)
            fact = _field_text(edge.get("fact")).strip()
            # 512 label cap already flagged on the item/result; the
            # 200-char render cap is a second cut of the same labels.
            label_render_cut = (
                _cut(subject, 200) or _cut(target, 200)
                or _cut(relation, 200)
                or edge.get("label_truncated") is True)
            if (_has_visible(subject[:200]) and _has_visible(target[:200])
                    and _has_visible(relation[:200])):
                line = f"- {_one_line(subject)[:200]} — {_one_line(relation)[:200]} → {_one_line(target)[:200]}"
                render_cut = render_cut or label_render_cut
            elif _has_visible(fact[:300]):
                line = f"- {_one_line(fact)[:300]}"
                render_cut = render_cut or label_render_cut or _cut(fact, 300)
            else:
                render_cut = render_cut or label_render_cut or _cut(fact, 300)
                continue
            if len(rows["edges"]) >= 8:
                render_cut = True
                break
            line, evidence = _derived(line, edge)
            rows["edges"].append((line, source_id, evidence))

        for community in result.communities:
            source_id = _stored_id(community.get("uuid"))
            if not source_id:
                continue
            name = _field_text(community.get("name")).strip()
            render_cut = render_cut or _cut(name, 240)
            if not _has_visible(name[:240]):
                name = ""
            summary = _field_text(community.get("summary")).strip()
            render_cut = render_cut or _cut(summary, 240)
            if not _has_visible(summary[:240]):
                summary = ""
            if name or summary:
                if len(rows["communities"]) >= 3:
                    render_cut = True
                    break
                line = f"- {_one_line(name or 'Community')[:240]}" + (
                    f": {_one_line(summary)[:240]}" if summary else "")
                line, evidence = _derived(line, community)
                rows["communities"].append((line, source_id, evidence))

        titles = {
            "episodes": "## Эпизоды\n",
            "entities": "## Сущности\n",
            "edges": "## Связи и факты\n",
            "communities": "## Сообщества\n",
        }
        parts: list[tuple[str, str | None, str | None, str | None]] = []
        for key in ("episodes", "entities", "edges", "communities"):
            if not rows[key]:
                continue
            if parts:
                parts.append(("\n\n", None, None, None))
            parts.append((titles[key], None, None, None))
            for index, (line, source_id, evidence) in enumerate(rows[key]):
                if index:
                    parts.append(("\n", None, None, None))
                parts.append((line, source_id, key, evidence))

        max_chars = max_tokens * 4
        remaining = max_chars
        rendered: list[str] = []
        visible_ids: list[str] = []
        sources = {"episodes": 0, "entities": 0, "edges": 0, "communities": 0}
        truncated = render_cut

        evidence_lines: list[str] = []
        for part, source_id, source_kind, evidence in parts:
            if len(part) > remaining:
                # Never render a partial source line unattested: the
                # model used to see a cut «- Память:» fragment that
                # source_ids/sources/evidence did not cover. A line
                # either fits whole and is attested, or is omitted
                # and the context is explicitly truncated.
                truncated = True
                break
            rendered.append(part)
            remaining -= len(part)
            if source_id and source_kind and source_id not in visible_ids:
                visible_ids.append(source_id)
                sources[source_kind] += 1
                if evidence:
                    evidence_lines.append(evidence)

        # A truncated underlying search makes the context partial too,
        # even when every rendered line fits.
        truncated = truncated or bool(getattr(result, "truncated", False))
        text = "".join(rendered)
        if truncated:
            text = text.rstrip() + "\n[Контекст обрезан по лимиту]"
        token_estimate = min(max_tokens, (len(text) + 3) // 4)

        if visible_ids:
            try:
                if deadline is None:
                    await record_recall(
                        self.graphiti,
                        user_id=self._checked_user_id(),
                        query=query,
                        object_uuids=visible_ids,
                    )
                else:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        raise TimeoutError("recall telemetry exceeded the retrieval budget")
                    # bounded_await, not wait_for: telemetry swallowing
                    # cancellation must not hold the answer path hostage.
                    await bounded_await(
                        record_recall(
                            self.graphiti,
                            user_id=self._checked_user_id(),
                            query=query,
                            object_uuids=visible_ids,
                        ),
                        remaining,
                    )
            except Exception as exc:  # telemetry must never break retrieval
                _safe_log("warning", "Recall telemetry failed closed from answer path: %s", safe_type_name(exc))

        # Failed scopes are validated ids (<=512) from search, so the
        # cap cannot cut in practice; flag it anyway rather than ever
        # attest a shortened scope name as the failed scope.
        truncated = truncated or any(
            _label_cut(x) for x in _bounded_bucket(result.failed_scopes))
        return ContextResult(
            text=text,
            token_estimate=token_estimate,
            sources=sources,
            source_ids=visible_ids,
            failed_scopes=[s for s in (
                _field_text(x, cap=_MAX_LABEL_TEXT)
                for x in _bounded_bucket(result.failed_scopes))
                if _has_visible(s)],
            evidence_text="\n".join(evidence_lines),
            truncated=truncated,
        )
