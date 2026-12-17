"""Bounded GraphRAG-inspired retrieval policy.

This module adds routing and synthesis policy only. It does not introduce a
second graph, database, ingestion path, or truth authority. Retrieval stays
on the existing memory substrate; storage engines (Graphiti, Neo4j,
LadybugDB, SQLite) are replaceable tools, never the foundation.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

from core.text_utils import (
    MC_VIRAMA_GLYPHS, fold_seen_lookalikes, safe_type_name,
    word_token_spans, word_tokens)


class RetrievalMode(str, Enum):
    AUTO = "auto"
    LOCAL = "local"
    GLOBAL = "global"
    DRIFT = "drift"


@dataclass(frozen=True)
class RetrievalPlan:
    requested_mode: RetrievalMode
    effective_mode: RetrievalMode
    use_episodes: bool
    use_entities: bool
    use_edges: bool
    use_communities: bool
    community_weight: float
    local_weight: float
    reason: str
    authoritative: bool = False
    writes_performed: bool = False

    def __post_init__(self) -> None:
        # A plan is a routing decision, never a truth/write authority, and its
        # weights multiply retrieval scores: a forged plan must not be able to
        # smuggle authoritative=True or NaN/negative weights into ranking.
        for name in ("requested_mode", "effective_mode"):
            # Real type, not isinstance: isinstance consults __class__, so
            # a hostile property raised KeyboardInterrupt/SystemExit with
            # its secret verbatim and a __class__=RetrievalMode spoof
            # passed here only to crash raw (KeyError) on the canonical
            # lookup below (probed 2026-12-17). An Enum with members
            # cannot be subclassed, so exact type loses no honest value.
            if type(getattr(self, name)) is not RetrievalMode:
                raise TypeError(f"{name} must be a RetrievalMode")
        if self.effective_mode is RetrievalMode.AUTO:
            raise ValueError("effective_mode must resolve to local|global|drift")
        for name in ("use_episodes", "use_entities", "use_edges", "use_communities"):
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be bool")
        for name in ("community_weight", "local_weight"):
            value = getattr(self, name)
            # Exact plain numbers only: a float subclass can lie in
            # comparisons and __mul__ and smuggle any ranking past checks.
            if type(value) not in (int, float):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and within [0, 1]")
        if type(self.reason) is not str or not self.reason.strip():
            raise ValueError("reason must be a non-empty string")
        if len(self.reason) > 200 or any(
            unicodedata.category(ch).startswith("C")
            or unicodedata.category(ch) in ("Mn", "Me")
            or ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS
            or _is_variation_selector(ch)
            for ch in self.reason
        ) or not any(
            unicodedata.category(ch)[0] in "LN"
            or unicodedata.category(ch) == "So"
            for ch in self.reason
        ):
            # Reason lands in receipts/logs: no bidi/newline forgery, no flood.
            raise ValueError("reason must be short and control-free")
        if self.authoritative is not False or self.writes_performed is not False:
            raise ValueError("a retrieval plan is never authoritative and performs no writes")
        # Only the three canonical bounded shapes exist. A hand-built plan
        # mixing local+community at full weight is a policy bypass, and an
        # explicit request must not silently resolve to a different mode.
        canonical = {
            RetrievalMode.LOCAL: (True, True, True, False, 0.0, 1.0),
            RetrievalMode.GLOBAL: (False, False, False, True, 1.0, 0.0),
            RetrievalMode.DRIFT: (True, True, True, True, 0.45, 0.55),
        }[self.effective_mode]
        actual = (
            self.use_episodes, self.use_entities, self.use_edges,
            self.use_communities, float(self.community_weight),
            float(self.local_weight),
        )
        if actual != canonical:
            raise ValueError("retrieval plan must use the canonical bounded weights")
        if (
            self.requested_mode is not RetrievalMode.AUTO
            and self.requested_mode is not self.effective_mode
        ):
            raise ValueError("explicit retrieval mode must match the effective mode")


# Cues match whole words (or word-initial stems for inflected forms), never
# bare substrings: "show"/"however" must not read as "how", "какой" as "как",
# "общежитие"/"общение" as "общ…", "wholesale" as "whole", "disconnected" as
# "connect". A false GLOBAL is the costly direction: it discards local memory.
_GLOBAL_WORDS = frozenset({
    "overall", "across", "whole", "global", "theme", "themes", "patterns",
    "trends", "entire", "corpus",
    "общий", "общая", "общее", "общие", "общего", "общей", "общем", "общих",
    "общую", "общим", "тема", "темы", "теме", "тему", "темой", "тем",
    # German (the user lives in Hamburg): exact forms only, so "Thema"
    # inside another word and "ganz" alone never reroute a local query.
    "insgesamt", "hauptthema", "hauptthemen", "gesamtthemen",
    "gesamtüberblick", "korpus", "gesamtbild", "überblick",
    # Inflected adjective forms: "allgemeine/globale Themen zeigen"
    # is the ordinary German spelling of the same global request.
    "allgemeine", "allgemeinen", "allgemeines", "allgemeiner",
    "globale", "globalen", "globales", "globaler",
})
_GLOBAL_STEMS = ("тенденц",)
_GLOBAL_PHRASES = ("main themes", "big picture", "в целом", "по всему",
                   "во всех", "im ganzen", "alle themen")

_DRIFT_WORDS = frozenset({
    "why", "how", "relationship", "relationships", "compare", "impact",
    "because", "почему", "как",
    "warum", "weshalb", "wieso", "beziehung", "beziehungen",
    "zusammenhang", "ursache",
    # Exact forms, not a "connect" stem: the stem also caught
    # Connecticut, connector(s) and connective tissue, none of which
    # asks how two memories relate.
    "connect", "connects", "connected", "connecting",
    "connection", "connections", "connectivity",
})
_DRIFT_STEMS = ("связ", "сравн", "влиян", "причин")

# Clause punctuation is kept as a boundary token (None in the sequence):
# negation scope ends at a comma, so "не знаю, покажи общие темы" keeps
# its honest cue while a distant same-clause negator still suppresses.
# The sequence comes from the central text_utils tokeniser
# (word_token_spans, include_digits=False, boundary_chars below):
# Unicode letters with combining-mark continuation, so a stressed
# negator/marker ("ni\u0301cht", "сло\u0301вом", "phráse") and
# mark-script words stay whole tokens for negation-scope distance
# instead of splitting/vanishing and routing GLOBAL, discarding local
# memory — the costly direction (probe 2026-12-16).  No local copy of
# the mark-token pattern: one tokeniser, one place to fix.
_CLAUSE_BOUNDARY_CHARS = ",.;:!?…"

# Glyphs that render as blank but are not whitespace/control, so strip()
# and category-C checks miss them: braille blank, Hangul fillers, object
# replacement and friends. Inside a cue word ("th<U+2800>emes") they split
# the word and evade routing; alone they attest a plan for an empty query.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    # Egyptian full/half blank (Lo) and musical null notehead (So)
    # render as nothing yet pass letter/symbol category checks:
    # "th<U+13441>emes" split the cue, a blank-only query/reason
    # attested as visible. Lost sign U+13443 / notehead U+1D158 stay.
    "\U00013441\U00013442\U0001d159")

# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) render as nothing inside a cue word, so the Mn
# category alone cannot separate them from visible combining accents
# (cafe + U+0301 stays legal): "th<U+180B>emes" split the cue.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc viramas / musical stems render as nothing on a Latin/Cyrillic base:
# "th<U+A9C0>emes" split the cue word and evaded GLOBAL routing, and an
# "ok"+virama reason was an invisible twin in receipts. Same set as
# core.erasure_guard / core.memory_import. Visible Mc vowel signs
# (e.g. U+093E in का) stay legal.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_variation_selector(ch: str) -> bool:
    return "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef"


# Characters that can never be dropped/separated by _normalize_query:
# printable ASCII, lowercase Cyrillic, German äöüß and plain quote/dash
# punctuation. None is a blank/Mc-virama/format-Mn glyph, none is
# Co/Cn/Me/Cf or a variation selector, and the only whitespace among
# them is the plain space (verified over the whole set 2026-12-17).
# A folded query made only of these needs no per-character audit:
# set(folded) + category per unique char cost ~1.4 ms of the ~2.1 ms
# normalisation of a 32k paste, on the fast-answer path. Anything
# outside the set takes the full audit below, unchanged.
_SAFE_QUERY_CHARS_RE = re.compile(r"[^\x20-\x7eа-яёäöüß«»—–…]")


def _normalize_query(query: str) -> str:
    """Cue-matching form only; the stored query is never rewritten.

    NFKC folds fullwidth/NBSP spellings of a cue to the honest one, and
    invisible glyphs (blank, private-use Co, unassigned Cn, variation
    selectors, Mc viramas, enclosing Me, format Cf) are dropped so they
    can neither split a cue word nor stand in for a query. A Cf between
    spaces stays a separator.
    """
    folded = unicodedata.normalize("NFKC", query).lower()
    if _SAFE_QUERY_CHARS_RE.search(folded) is None:
        # No droppable glyph can be present and plain space is the
        # only possible whitespace, so split/join only strips ends
        # and collapses space runs; already-clean text is itself.
        if folded[:1] != " " and folded[-1:] != " " \
                and "  " not in folded:
            return folded
        return " ".join(folded.split())
    # The drop/space decision depends only on the character itself, so
    # decide once per unique char and apply with str.translate: NFKC
    # expands some glyphs ~18x (U+FDFA), and a per-char Python loop
    # over the expansion made an allowed 200k query take ~2.1s just
    # to choose a retrieval mode.
    table = {}
    for ch in set(folded):
        category = unicodedata.category(ch)
        if (ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS or ch in _FORMAT_MN
                or category in ("Co", "Cn", "Me")
                or _is_variation_selector(ch)):
            table[ord(ch)] = None
        elif category == "Cf":
            # Format chars (ZWJ, bidi) can be honest separators, so they
            # become a space rather than glue: joining "why<ZWJ>connect"
            # would lose both cues. A bidi split inside one cue word then
            # evades to LOCAL, which keeps local evidence — the safe side.
            table[ord(ch)] = " "
    if table:
        folded = folded.translate(table)
    return " ".join(folded.split())


def _coerce_mode(mode: str | RetrievalMode | None) -> RetrievalMode:
    # Real type, not isinstance (see RetrievalPlan.__post_init__): a
    # hostile __class__ leaked its secret through plan_retrieval and a
    # __class__=RetrievalMode spoof was returned as the mode, crashing
    # raw on .value (probed 2026-12-17). Spoofs fall through to the
    # exact-str refusal below.
    if type(mode) is RetrievalMode:
        return mode
    if mode is None:
        return RetrievalMode.AUTO
    if type(mode) is not str:
        # A str subclass can lie in strip()/lower() and reroute the request.
        raise TypeError("retrieval mode must be auto|local|global|drift")
    value = mode.strip().lower()
    if not value:
        return RetrievalMode.AUTO
    try:
        return RetrievalMode(value)
    except ValueError as exc:
        raise ValueError("retrieval mode must be auto|local|global|drift") from exc


# A negated cue asks for the opposite route: "не в целом, а только эта
# запись" / "not overall, just this note" / "keine globalen Themen"
# must not discard local memory as GLOBAL. Negation scope is the
# clause: a negator up to six tokens before a cue in the same clause
# ("не нужно мне сейчас общих тем", "do not show me the overall
# themes") suppresses that occurrence only, and a post-cue refusal
# ("общие темы не нужны", "overall themes are not needed") does too.
# A clause boundary ends the scope, so "не знаю, покажи общие темы"
# keeps its honest cue. "not only / не только / nicht nur" is an
# inclusion, not a negation, and keeps its cue. Erring LOCAL is the
# safe side: local evidence is kept, community context is merely lost.
_NEGATORS = frozenset({
    "не", "без", "вместо", "not", "no", "never", "without", "instead",
    "nicht", "kein", "keine", "keinen", "ohne", "statt",
})
_NEGATION_EXCEPTIONS = frozenset({"only", "только", "nur"})
# Post-cue refusal needs its need-word: bare "themes not ..." with
# "only" after it is inclusion, and other continuations are not a
# refusal of the cue itself.
_REFUSAL_WORDS = frozenset({
    "needed", "wanted", "required", "necessary",
    "нужны", "нужно", "нужна", "нужен", "надо",
    "nötig", "gewünscht", "erforderlich",
})


def _is_negated(sequence: list, start: int, end: int | None = None) -> bool:
    for i in range(start - 1, max(-1, start - 7), -1):
        word = sequence[i]
        if word is None:  # clause boundary ends negation scope
            break
        # "don't / can't / won't" tokenise as don/can/won + t.
        if word in ("don", "can", "won") and i + 1 < start \
                and sequence[i + 1] == "t":
            return True
        if word in _NEGATORS:
            if i + 1 < start and sequence[i + 1] in _NEGATION_EXCEPTIONS:
                continue
            return True
    # Post-cue refusal within the same clause: negator + need-word up
    # to three tokens after the cue ("themes are not needed").
    stop = start + 1 if end is None else end
    for i in range(stop, min(len(sequence) - 1, stop + 3)):
        if sequence[i] is None:
            break
        if sequence[i] in _NEGATORS \
                and sequence[i + 1] in _REFUSAL_WORDS:
            return True
    return False


# A cue named as a word/phrase is a mention, not a request:
# "запись со словом почему" / "the phrase overall themes" asks about
# one local entry. The marker must sit within two tokens before the
# cue in the same clause; an honest cue elsewhere still routes.
_MENTION_MARKERS = frozenset({
    "слово", "слова", "словом", "фраза", "фразы", "фразу", "термин",
    "термина", "выражение", "word", "phrase", "term", "expression",
    "wort", "begriff", "ausdruck",
})


def _is_mentioned(sequence: list, start: int) -> bool:
    for i in range(start - 1, max(-1, start - 3), -1):
        if sequence[i] is None:
            break
        if sequence[i] in _MENTION_MARKERS:
            return True
    return False


# "overall, but only this note" restricts the answer to one entry
# even without a negator; GLOBAL would discard exactly that entry.
# The noun is required: "only this week" restricts time, not scope.
_RESTRICTION_HEADS = frozenset({"only", "just", "только", "лишь", "nur"})
_RESTRICTION_DEMOS = frozenset({
    "this", "that", "эта", "эту", "этот", "это", "diese", "dieser",
    "diesem", "diesen",
})
_RESTRICTION_NOUNS = frozenset({
    "note", "entry", "record", "one", "запись", "заметка", "заметку",
    "notiz", "eintrag",
})


def _restricted_to_one(sequence: list) -> bool:
    for i in range(len(sequence) - 2):
        if (sequence[i] in _RESTRICTION_HEADS
                and sequence[i + 1] in _RESTRICTION_DEMOS
                and sequence[i + 2] in _RESTRICTION_NOUNS):
            return True
    return False


_QUOTE_PAIRS = {"«": "»", "„": "“", "“": "”", "‘": "’", '"': '"'}


def _quoted_spans(text: str) -> list:
    """Paired-quote spans; an unpaired quote suppresses nothing.

    A cue inside quotes is quoted speech ("он написал «общие темы»
    — найди запись"), not the asker's routing request. Single
    quotes count only at word boundaries, so "don't" never opens one.
    """
    if not any(q in text for q in "«„“‘\"'"):
        return []  # fast path: most queries carry no quotes at all
    spans = []
    i = 0
    while i < len(text):
        ch = text[i]
        closer = _QUOTE_PAIRS.get(ch)
        if ch == "'" and (i == 0 or text[i - 1] in " ([{—-"):
            closer = "'"
        if closer is None:
            i += 1
            continue
        end = text.find(closer, i + 1)
        if end == -1 or (ch == "'" and end + 1 < len(text)
                         and text[end + 1].isalnum()):
            i += 1
            continue
        spans.append((i, end))
        i = end + 1
    return spans


def _has_cue(sequence: list[str], exact, stems, phrases=()) -> bool:
    negated_cue_at = -2
    for i, word in enumerate(sequence):
        if word is not None and (word in exact
                                 or (stems and word.startswith(stems))):
            # A cue cluster shares its negation: "don't give overall
            # themes" negates both words, not only the first.
            if _is_negated(sequence, i) or i == negated_cue_at + 1:
                negated_cue_at = i
                continue
            if _is_mentioned(sequence, i):
                continue
            return True
    # Phrases match whole adjacent words, never substrings: "в
    # целомости", "xво всех" and "main themesx" contain a global
    # phrase inside other words but ask about one local thing, and a
    # false GLOBAL discards local memory. Token adjacency also lets
    # honest punctuation ("в-целом", "(во всех)") keep its cue.
    present = set(sequence) if phrases else ()
    for phrase in phrases:
        parts = phrase.split()
        if parts[0] not in present:
            continue  # a 190k paste paid a full scan per absent phrase
        width = len(parts)
        if any(sequence[i:i + width] == parts
               and not _is_negated(sequence, i, i + width)
               and not _is_mentioned(sequence, i)
               for i in range(len(sequence) - width + 1)):
            return True
    return False


# Cue-matching fold for one sequence token; the stored query and the
# normalised form are never rewritten. A stress mark is not a different
# word: "ni\u0301cht"/"kéine"/"phráse"/"сло\u0301вом" are the negator /
# mention marker a reader sees, and missing them routed GLOBAL. Only
# acute/grave (U+0300/U+0301) drop — letter-forming diacritics stay, so
# ä/ö/ü (gesamtüberblick, nötig), й (общий) and ё keep their identity.
# Exotic look-alikes fold via the central seen-text table ("nᴏt",
# "nοt"), and a mixed Latin/Cyrillic token folds its minority look-alikes
# to the majority script ("nоt" with Cyrillic о, "общиe" with Latin e):
# no honest EN/RU/DE word mixes the scripts, so the mix is a twin of the
# word it renders as. A tie folds to whichever side is a known cue /
# negator / marker word ("nо" -> "no"), else to Latin.
_CYR_TO_LAT = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y",
})
_LAT_TO_CYR = str.maketrans({
    "a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у",
})
_KNOWN_WORDS = frozenset(
    _GLOBAL_WORDS | _DRIFT_WORDS | _NEGATORS | _NEGATION_EXCEPTIONS
    | _REFUSAL_WORDS | _MENTION_MARKERS | _RESTRICTION_HEADS
    | _RESTRICTION_DEMOS | _RESTRICTION_NOUNS
    | {part for phrase in _GLOBAL_PHRASES for part in phrase.split()})


@lru_cache(maxsize=8192)
def _fold_token(token: str) -> str:
    if token.isascii():
        return token  # no marks, look-alikes or script mix possible
    folded = fold_seen_lookalikes(token)
    if not folded.isascii():
        decomposed = unicodedata.normalize("NFD", folded)
        if "\u0300" in decomposed or "\u0301" in decomposed:
            folded = unicodedata.normalize(
                "NFC", decomposed.replace("\u0300", "").replace("\u0301", ""))
    latin = sum(1 for ch in folded if "a" <= ch <= "z" or ch in "äöüß")
    cyrillic = sum(1 for ch in folded if "\u0430" <= ch <= "\u044f"
                   or ch == "ё")
    if latin and cyrillic:
        if latin > cyrillic:
            folded = folded.translate(_CYR_TO_LAT)
        elif cyrillic > latin:
            folded = folded.translate(_LAT_TO_CYR)
        else:
            as_latin = folded.translate(_CYR_TO_LAT)
            as_cyrillic = folded.translate(_LAT_TO_CYR)
            folded = (as_cyrillic if as_cyrillic in _KNOWN_WORDS
                      and as_latin not in _KNOWN_WORDS else as_latin)
    return folded


def plan_retrieval(query: str, mode: str | RetrievalMode | None = None) -> RetrievalPlan:
    """Choose a bounded read-side mode using deterministic query cues."""
    requested = _coerce_mode(mode)
    if query is None:
        raise ValueError("query is empty")
    if type(query) is not str:
        # A str subclass can lie in lower()/split() and forge routing cues.
        raise TypeError("query must be a string")
    if len(query) > 200_000:
        raise ValueError("query is too large to plan retrieval")
    normalized = _normalize_query(query)
    if not normalized or not any(
        unicodedata.category(ch)[0] in "LN"
        or unicodedata.category(ch) == "So"
        for ch in normalized
    ):
        # Invisible/combining/punctuation-only text is not a query: it must
        # not be attested with a routing plan as if memory was searched.
        raise ValueError("query is empty")

    effective = requested
    reason = f"explicit_{requested.value}"
    if requested is RetrievalMode.AUTO:
        spans = _quoted_spans(normalized)
        if not spans:
            # No paired quotes (the common case): token positions
            # decide nothing, so take the findall token list instead
            # of building a (token, start, end) tuple per token —
            # same central tokeniser, same sequence, ~1/3 cheaper
            # on a long paste. An unpaired quote suppresses nothing
            # either, so it lands here too, as before.
            words = [
                _fold_token(token)
                if token not in _CLAUSE_BOUNDARY_CHARS else None
                for token in word_tokens(
                    normalized, include_digits=False,
                    boundary_chars=_CLAUSE_BOUNDARY_CHARS)]
        else:
            words = []
            span_at = 0
            for token, start, _end in word_token_spans(
                    normalized, include_digits=False,
                    boundary_chars=_CLAUSE_BOUNDARY_CHARS):
                while span_at < len(spans) and spans[span_at][1] < start:
                    span_at += 1
                quoted = (span_at < len(spans)
                          and spans[span_at][0] < start < spans[span_at][1])
                # Quoted tokens become clause boundaries: quoted speech
                # neither routes nor carries negation into the request.
                words.append(_fold_token(token) if not quoted
                             and token not in _CLAUSE_BOUNDARY_CHARS
                             else None)
        if (_has_cue(words, _GLOBAL_WORDS, _GLOBAL_STEMS, _GLOBAL_PHRASES)
                and not _restricted_to_one(words)):
            effective = RetrievalMode.GLOBAL
            reason = "auto_global_corpus_or_theme_cue"
        elif _has_cue(words, _DRIFT_WORDS, _DRIFT_STEMS):
            effective = RetrievalMode.DRIFT
            reason = "auto_drift_relational_or_explanatory_cue"
        else:
            effective = RetrievalMode.LOCAL
            reason = "auto_local_default"

    if effective is RetrievalMode.LOCAL:
        return RetrievalPlan(requested, effective, True, True, True, False, 0.0, 1.0, reason)
    if effective is RetrievalMode.GLOBAL:
        return RetrievalPlan(requested, effective, False, False, False, True, 1.0, 0.0, reason)
    if effective is RetrievalMode.DRIFT:
        return RetrievalPlan(requested, effective, True, True, True, True, 0.45, 0.55, reason)
    raise AssertionError("AUTO must resolve to a concrete retrieval mode")


_COLLECTIONS = ("episodes", "entities", "edges", "communities")
_APPLIED_ATTR = "_graphrag_weights_applied"
# Private token inside the applied signature: a result pre-marked by hand
# with a guessed tuple must fail closed, not skip weighting as if done.
_APPLIED_TOKEN = object()
_MAX_RESULT_ITEMS = 100_000


def _clean_score(item: dict) -> float:
    """A malformed retrieval score demotes the item; it must not crash recall
    or poison sorting (NaN) for every other item."""
    value = dict.get(item, "score", 0.0)
    if type(value) not in (int, float):
        return 0.0
    if type(value) is int:
        # Clamp as int first: float(10**10000) raises OverflowError and a
        # malformed score must demote, never crash recall.
        return float(max(-1_000_000, min(1_000_000, value)))
    if not math.isfinite(value):
        return 0.0
    # Retrieval scores are small; an absurd magnitude would pin the item
    # at the top of every ranking forever.
    return max(-1e6, min(1e6, value))


def _digest_scalar(value) -> bytes:
    """Bounded, total encoding of one key/value for the content digest.

    repr() is neither: a hostile key's __repr__ raised BaseException
    with its secret message out of the digest (after the collections
    were already weighted, so a retry compounded the weights), and a
    huge-int field (10**5000) hit the int->str limit the same way
    (probe 2026-12-17, HOLES=5/7). Exact scalars encode by value
    without repr; anything else binds by type name and identity only,
    like nested values always did.
    """
    if value is None or type(value) is bool or type(value) is float:
        return f"{safe_type_name(value)}:{value!r};".encode()
    if type(value) is int:
        magnitude = abs(value)
        body = magnitude.to_bytes((magnitude.bit_length() + 7) // 8, "little")
        return b"int:" + (b"-" if value < 0 else b"+") + body + b";"
    if type(value) is str:
        raw = value.encode("utf-8", "surrogatepass")
        return b"str:" + str(len(raw)).encode() + b":" + raw + b";"
    return f"{safe_type_name(value)}@{id(value)};".encode()


def _content_digest(result, collections: dict[str, list]) -> str:
    """Digest of the weighted state the applied signature attests.

    The signature used to bind only the plan: mutating the result after an
    honest application (injecting a local episode into a GLOBAL result,
    raising a score, forging an id) and re-applying the same plan was a
    no-op, so the forged state inherited the attestation (Страж
    2026-12-16). Bind collection order, item identity and every scalar
    field; nested non-scalar values bind by identity only.
    """
    digest = hashlib.sha256()
    for name in _COLLECTIONS:
        collection = collections[name]
        digest.update(name.encode())
        digest.update(str(len(collection)).encode())
        try:
            total = getattr(result, f"total_{name}", None)
        except BaseException:
            # A hostile totals property is caller code: its
            # KeyboardInterrupt/SystemExit(secret) must not escape.
            raise ValueError("result totals are not readable") from None
        digest.update(b"|total:" + _digest_scalar(total) + b"|")
        for item in collection:
            digest.update(f"|item:{id(item)}|".encode())
            entries = sorted(
                (_digest_scalar(key), _digest_scalar(dict.get(item, key)))
                for key in item
            )
            for key_bytes, value_bytes in entries:
                digest.update(key_bytes)
                digest.update(b"=")
                digest.update(value_bytes)
    return digest.hexdigest()


def apply_mode_weights(result, plan: RetrievalPlan):
    """Reweight an existing SearchResult without creating new evidence.

    The underlying Graphiti scores remain retrieval scores. This function only
    changes application-side ranking for context assembly. Applying the same
    plan twice is a no-op (weights must not compound); applying a different
    plan to an already-weighted result fails visibly instead of silently
    squaring the ranking.
    """
    if type(plan) is not RetrievalPlan:
        # A subclass can override __post_init__ and skip every check.
        raise TypeError("plan must be a RetrievalPlan")
    # Frozen is not tamper-proof (object.__setattr__): revalidate at use.
    plan.__post_init__()

    # Validate every collection before mutating anything, so a malformed
    # result is rejected whole rather than half-weighted.
    collections: dict[str, list] = {}
    for name in _COLLECTIONS:
        try:
            collection = getattr(result, name, None)
        except BaseException:
            # Hostile property on the result: caller code must not
            # escape as KeyboardInterrupt/SystemExit(secret).
            raise TypeError(f"result.{name} is not readable") from None
        # Exact plain containers only: list/dict subclasses can lie in
        # iteration, get(), clear() and sort() during weighting.
        if type(collection) is not list or not all(
            type(item) is dict for item in collection
        ):
            raise TypeError(f"result.{name} must be a list of dicts")
        collections[name] = collection
    if sum(len(c) for c in collections.values()) > _MAX_RESULT_ITEMS:
        raise ValueError("result is too large to weight")

    signature = (
        _APPLIED_TOKEN,
        plan.use_episodes, plan.use_entities, plan.use_edges,
        plan.use_communities, plan.community_weight, plan.local_weight,
        plan.requested_mode, plan.effective_mode,
    )
    try:
        already = getattr(result, _APPLIED_ATTR, None)
    except BaseException:
        raise ValueError("mode-weights signature is not readable") from None
    if already is not None:
        # Never trust a foreign __eq__: an object whose __eq__ always
        # returns True attested "already weighted" and skipped GLOBAL
        # clearing of local evidence (Страж 2026-12-16). Only the exact
        # tuple this function minted, token by identity and every element
        # of the exact type, counts as applied.
        if (
            type(already) is tuple
            and len(already) == len(signature) + 1
            and already[0] is _APPLIED_TOKEN
            and all(
                type(got) is type(want) and got == want
                for got, want in zip(already[1:-1], signature[1:])
            )
        ):
            # Same plan is a no-op only over the exact state that was
            # weighted: a mutated result must not inherit the attestation.
            if type(already[-1]) is str and already[-1] == _content_digest(
                    result, collections):
                return result
            raise ValueError(
                "mode weights already applied to this result and the "
                "result changed since application")
        raise ValueError("mode weights already applied to this result with a different plan")

    # Preflight the signature write before mutating anything: a slotted or
    # frozen result used to lose the signature silently (setattr swallowed)
    # and a second application compounded the weights despite the promised
    # no-op (Страж 2026-12-16). Refuse whole, like the totals preflight.
    try:
        setattr(result, _APPLIED_ATTR, signature)
    except BaseException:
        raise TypeError(
            "result does not accept the mode-weights signature") from None
    try:
        delattr(result, _APPLIED_ATTR)
    except BaseException:
        pass  # a leftover plan-only mark fails closed on re-application
    # Surface hostile totals before mutating anything: the digest reads
    # them, and a failure there must reject the result whole.
    _content_digest(result, collections)
    original_totals = {}
    for name in _COLLECTIONS:
        try:
            original_totals[name] = getattr(result, f"total_{name}", None)
        except BaseException:
            raise ValueError("result totals are not readable") from None

    # AUTO chose GLOBAL from a cue, not the user: if no community context
    # exists, discarding the local evidence would answer from nothing.
    # An explicit GLOBAL request keeps its honest empty result.
    auto_global_fallback = (
        plan.requested_mode is RetrievalMode.AUTO
        and plan.effective_mode is RetrievalMode.GLOBAL
        and not collections["communities"]
        and any(collections[name] for name in ("episodes", "entities", "edges"))
    )

    keep = {
        "episodes": plan.use_episodes or auto_global_fallback,
        "entities": plan.use_entities or auto_global_fallback,
        "edges": plan.use_edges or auto_global_fallback,
        "communities": plan.use_communities,
    }
    weights = {
        "episodes": 1.0 if auto_global_fallback else plan.local_weight,
        "entities": 1.0 if auto_global_fallback else plan.local_weight,
        "edges": 1.0 if auto_global_fallback else plan.local_weight,
        "communities": plan.community_weight,
    }
    # Preflight the totals writes before mutating any collection: a
    # result whose totals reject assignment must fail whole, not leave
    # half-weighted collections behind.
    final_lengths = {
        name: len(collections[name]) if keep[name] else 0 for name in _COLLECTIONS
    }
    # Snapshot before the first write: a stateful setter can accept the
    # preflight and raise BaseException(secret) on a later totals or
    # signature write, after GLOBAL clearing / weighting already
    # happened. Any failure from here rolls the result back whole and
    # surfaces as a clean TypeError, never the caller's exception and
    # never a half-weighted result a retry would compound.
    snapshot_lists = {name: list(collections[name]) for name in _COLLECTIONS}
    snapshot_items = {}
    for name in _COLLECTIONS:
        for item in collections[name]:
            snapshot_items.setdefault(id(item), (item, dict(item)))

    def _rollback() -> None:
        for item, saved in snapshot_items.values():
            dict.clear(item)
            dict.update(item, saved)
        for name in _COLLECTIONS:
            collections[name][:] = snapshot_lists[name]
            try:
                setattr(result, f"total_{name}", original_totals[name])
            except BaseException:
                pass
        try:
            delattr(result, _APPLIED_ATTR)
        except BaseException:
            pass  # a leftover mark fails closed on re-application

    try:
        result.total_episodes = final_lengths["episodes"]
        result.total_entities = final_lengths["entities"]
        result.total_edges = final_lengths["edges"]
        result.total_communities = final_lengths["communities"]

        # id(item) -> (weight applied, original cleaned score). The same
        # dict shared by collections with different weights (episodes vs
        # communities in DRIFT) cannot carry both scores: later
        # occurrences get a copy weighted for their own collection
        # instead of the first one's weight.
        weighted: dict[int, tuple[float, float]] = {}
        for name in _COLLECTIONS:
            collection = collections[name]
            if not keep[name]:
                collection.clear()
                continue
            weight = weights[name]
            for index, item in enumerate(collection):
                prior = weighted.get(id(item))
                if prior is None:
                    original = _clean_score(item)
                    weighted[id(item)] = (weight, original)
                    item["score"] = original * weight
                elif prior[0] != weight:
                    replacement = dict(item)
                    replacement["score"] = prior[1] * weight
                    collection[index] = replacement
            collection.sort(key=lambda item: item["score"], reverse=True)

        result.total_episodes = len(collections["episodes"])
        result.total_entities = len(collections["entities"])
        result.total_edges = len(collections["edges"])
        result.total_communities = len(collections["communities"])
        # Never attest silently: without the signature a re-application
        # would compound the weights, so fail loudly instead.
        setattr(result, _APPLIED_ATTR,
                signature + (_content_digest(result, collections),))
    except BaseException:
        _rollback()
        raise TypeError(
            "result does not accept mode weighting whole") from None
    return result
