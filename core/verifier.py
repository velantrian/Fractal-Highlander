"""Highlander Agent v6 — Two-Tier Deterministic + Optional NLI Verifier.

Closes audit v5 findings:
- Whole-sentence verbatim quote verification (no partial-quote negation drops).
- Unicode word-boundary negation, modality, and unit/currency extraction.
- Symmetric negation & modality checks (blocks both dropped and hallucinated negations).
- Bound (number, unit/currency) pairs with unary sign preservation
  (blocks swapped bindings like €12/50 ГБ -> €50/12 ГБ and sign drops).
- Strict eligibility gate (owner_scope, primary tier, verified status, untainted).
- UTC ISO-8601 supersedes DAG resolution that preserves unresolved 3rd-source conflicts.
- Optional Tier-2 NLI hook; without NLI the deterministic tier confirms
  only extractive answers (source words in order, droppable but never
  added, substituted or reordered). A lexical-overlap ratio confirmed
  entity substitutions (Alice Smith -> Bob Jones as CEO, Paris -> Berlin
  as capital, penicillin -> aspirin) at 0.6-0.75 overlap, so paraphrase
  without NLI abstains as UNKNOWN instead of attesting (2026-12-17).
"""
from __future__ import annotations

import math
import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Callable, Iterable, Literal, Optional, Sequence

from core.text_utils import (
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_non_ascii_decimal_digit,
    word_tokens,
)

VerdictStatus = Literal["CONFIRMED", "CONTRADICTED", "UNKNOWN"]
NLILabel = Literal["entailment", "contradiction", "neutral"]

__all__ = [
    "Source", "NLIResult", "VerificationResult", "ConflictResolution",
    "CriticalTokens", "HighlanderVerifier", "normalize_text",
    "split_sentences", "parse_utc", "extract_critical",
]

_MAX_TEXT_CHARS = 200_000
_MAX_ID_CHARS = 512
_MAX_SOURCES = 1_000
# Mongolian FVS included: "n<FVS>ot" lost its negation in
# extract_critical and "src<FVS>1" minted a twin source id (2026-12-16).
# Egyptian blanks / null notehead / Khitan filler / Egyptian modifiers
# (13441/13442/1D159/16FE4/13440/13447-13455) did the same (2026-12-16);
# lost signs 13443-13446 stay visible.
_BLANK_GLYPHS = frozenset(
    "\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180f"
    "\u2800\u303f\u3164\uffa0\ufffc\U00016fe4"
    "\U00013440\U00013441\U00013442\U0001d159"
    "\U00013447\U00013448\U00013449\U0001344a\U0001344b\U0001344c"
    "\U0001344d\U0001344e\U0001344f\U00013450\U00013451\U00013452"
    "\U00013453\U00013454\U00013455")


# Mc-category viramas / musical stems render invisibly yet are neither
# Cf nor Mn/Me, so category checks alone let them mint twin source ids
# and owner scopes. Same set as config/identity; visible Mc vowel signs
# (e.g. U+093E) stay legal.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_invisible(ch: str) -> bool:
    o = ord(ch)
    return (
        ch in _BLANK_GLYPHS
        or ch in _MC_VIRAMAS
        or o == 0x034F
        or 0xFE00 <= o <= 0xFE0F
        or 0xE0100 <= o <= 0xE01EF
        or unicodedata.category(ch) in ("Cf", "Cn", "Co", "Cs", "Me", "Zl", "Zp")
    )


def _has_invisible(value: str) -> bool:
    # Distinct-alphabet scan: invisibility is a per-character
    # property, so checking each distinct glyph once is equivalent
    # and turns a 200k-char eligibility/split scan from per-char
    # Python into a set build (probed 2026-12-16).
    return any(_is_invisible(ch) for ch in set(value))


def _plain_id(value: object) -> bool:
    # Colon twins render as the honest ":" delimiter in owner_scope
    # ("velan:highlander_dev") / source_id / conflict_key / supersedes
    # while minting a parallel scope or source beside it (central
    # registry, probed 2026-12-16). This was also the only identifier
    # guard without an NFKC-stability check: fullwidth/small colon,
    # fullwidth slash/bracket and superscript digits attested
    # verbatim and dodged exact DAG/conflict grouping; path/bracket
    # and box look-alikes are NFKC-stable, so they need the central
    # registries too. Honest ASCII ":" and "/" stay legal.
    return (
        type(value) is str
        and 0 < len(value) <= _MAX_ID_CHARS
        and value == value.strip()
        and unicodedata.normalize("NFKC", value) == value
        and not _has_invisible(value)
        and not has_non_ascii_decimal_digit(value)
        and not any(ch in IDENTIFIER_COLON_LOOKALIKES
                    or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
                    or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
                    for ch in value)
        and any(unicodedata.category(ch)[0] in "LN" for ch in value)
    )


def _plain_text(value: object) -> bool:
    return (
        type(value) is str
        and 0 < len(value) <= _MAX_TEXT_CHARS
        and not _has_invisible(value)
        and any(unicodedata.category(ch)[0] in "LN" for ch in set(value))
    )


def _threshold(value: object, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return float(value)


@dataclass(frozen=True)
class Source:
    source_id: str
    text: str
    status: str = "verified"
    primary: bool = True
    evidence_tier: str = "primary"
    owner_scope: str = "velan:highlander_dev"
    date: str = ""
    conflict_key: str = ""
    supersedes: str = ""
    tainted: bool = False


@dataclass(frozen=True)
class NLIResult:
    label: NLILabel
    score: float = 1.0


NLIChecker = Callable[[str, str], NLIResult]


@dataclass(frozen=True)
class VerificationResult:
    status: VerdictStatus
    reason: str
    verified_source_ids: tuple[str, ...] = ()
    matched_quote: str = ""
    nli_result: Optional[NLIResult] = None


@dataclass(frozen=True)
class ConflictResolution:
    conflict_key: str
    status: Literal["resolved", "contradicted", "empty"]
    active_sources: tuple[Source, ...] = ()
    superseded_ids: tuple[str, ...] = ()
    winner: Optional[Source] = None
    reason: str = ""


# --- Normalization & sentence segmentation -----------------------------

_PUNCT_EDGE = " .!?;,:—–-\"'«»()[]"

_STOPWORDS = frozenset({
    # Russian functional words
    "и", "в", "во", "на", "по", "для", "из", "к", "ко", "о", "об", "от", "до",
    "за", "при", "под", "над", "через", "между", "у", "с", "со", "а", "но",
    "или", "да", "же", "ли", "бы", "то", "это", "что", "как", "где", "когда",
    "какой", "какая", "какие", "все", "всё", "уже", "еще", "ещё", "только",
    "так", "также", "был", "была", "были", "есть", "будет", "быть",
    # English functional words
    "the", "and", "for", "from", "with", "that", "this", "are", "was", "were",
    "has", "have", "had", "into", "onto", "under", "over", "about", "does",
    "did", "its", "their", "there", "here", "where", "when", "what", "which",
    "who", "how", "can", "will", "all", "any", "but", "only", "also",
})

# Word-boundary negation cues (RU + EN)
_NEG_RE = re.compile(
    r"(?<!\w)("
    r"не|нет|ни|никогда|никак|нельзя|отсутствует|отсутствуют|"
    r"отмен[её]н\w*|отмен\w*|запрещ[её]н\w*|невозможно|неверно|ложно|"
    r"неправда|отрица\w*|опроверг\w*|опроверга\w*|без|"
    # non- prefix (2026-12-17): "non-refundable/non-profit/
    # non-toxic" confirmed the flipped bare adjective; the
    # hyphenated prefix was no negation cue at all.
    r"not|no|never|none|non|cannot|can't|won't|don't|doesn't|didn't|"
    r"isn't|aren't|wasn't|weren't|cancel(?:led|ed)?|forbidden|false|absent|without|"
    r"refut\w*|denied|denies|disprov\w*|unconfirmed"
    r")(?!\w)",
    re.IGNORECASE,
)

# Word-boundary modality / hypothetical cues (RU + EN)
_MODAL_RE = re.compile(
    r"(?<!\w)("
    r"планиру\w*|запланирован\w*|собира\w*|намерен\w*|ожидается|"
    r"возможно|вероятно|предположительно|обсуждал\w*|черновик\w*|"
    r"если\s+бы|"
    r"planned|scheduled|proposed|intends?|planning|expected|"
    r"possibly|maybe|probably|would|could|might|hypothetical|draft|"
    # may/must/plans/set to were missing: a plain owner claim
    # confirmed on may/must/plans-to/set-to evidence (2026-12-16).
    r"will|shall|should|may|must|plans|set\s+to"
    r")(?!\w)",
    re.IGNORECASE,
)

_MODALITY_FAMILIES = (
    ("plan", ("планиру", "запланирован", "planned", "planning",
              "plans", "set")),
    ("schedule", ("scheduled",)),
    ("propose", ("proposed",)),
    ("intend", ("собира", "намерен", "intend")),
    ("expect", ("ожидается", "expected")),
    ("possible", ("возможно", "possibly", "maybe", "might", "could",
                  "may")),
    ("probable", ("вероятно", "probably")),
    ("presumed", ("предположительно",)),
    ("discussed", ("обсуждал",)),
    ("draft", ("черновик", "draft")),
    ("hypothetical", ("если бы", "hypothetical", "would")),
    ("future", ("will", "shall")),
    ("should", ("should",)),
    ("must", ("must",)),
)


def _modality_families(modalities) -> frozenset:
    """Canonical modality families for the symmetric check.

    Raw matched forms differ by inflection (planned/planning,
    планиру*/запланирован*); comparing raw strings would call the
    same modality hallucinated.  Unknown forms keep their own name.
    """
    families = set()
    for form in modalities:
        for family, prefixes in _MODALITY_FAMILIES:
            if form.startswith(prefixes):
                families.add(family)
                break
        else:
            families.add(form)
    return frozenset(families)


# Dates & technical IDs
_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
_TECH_ID_RE = re.compile(
    r"(?<![A-Za-z0-9_-])("
    r"[A-Z]{2,}[A-Z0-9_-]*|"
    r"[A-Za-z]+[-_]\d+[A-Za-z0-9_-]*|"
    r"[A-Za-z]+\d+[A-Za-z0-9_-]*"
    r")(?![A-Za-z0-9_-])"
)

# Canonical unit mapping (strictly word-bounded for alphabetic units)
_UNIT_CANON = {
    "$": "usd",
    "usd": "usd",
    "долл": "usd",
    "€": "eur",
    "eur": "eur",
    "евро": "eur",
    "₽": "rub",
    "rub": "rub",
    "руб": "rub",
    "£": "gbp",
    "gbp": "gbp",
    "кг": "kg",
    "kg": "kg",
    "г": "g",
    "гр": "g",
    "g": "g",
    "мг": "mg",
    "mg": "mg",
    "кб": "kb",
    "kb": "kb",
    "мб": "mb",
    "mb": "mb",
    "гб": "gb",
    "gb": "gb",
    "тб": "tb",
    "tb": "tb",
    "мс": "ms",
    "ms": "ms",
    "%": "pct",
    **{w: "pct" for w in ("percent","процент","процента","процентов","проценты")},
    **{w: "km" for w in ("km","км","kilometre","kilometres","kilometer","kilometers",
                          "километр","километра","километров","километры")},
    **{w: "mile" for w in ("mile","miles","миля","мили","миль","милю")},
    **{w: "cm" for w in ("cm","см","centimetre","centimetres","centimeter","centimeters",
                          "сантиметр","сантиметра","сантиметров")},
    **{w: "mm" for w in ("mm","мм","millimetre","millimetres","millimeter","millimeters",
                          "миллиметр","миллиметра","миллиметров")},
    **{w: "litre" for w in ("litre","litres","liter","liters","литр","литра","литров","литры")},
    **{w: "gallon" for w in ("gallon","gallons","галлон","галлона","галлонов")},
    **{w: "sec" for w in ("second","seconds","sec","secs","секунда","секунды","секунд","секунду")},
    **{w: "min" for w in ("minute","minutes","min","mins","минута","минуты","минут","минуту")},
    **{w: "hour" for w in ("hour","hours","час","часа","часов","часы")},
    **{w: "day" for w in ("day","days","день","дня","дней","дни")},
    **{w: "week" for w in ("week","weeks","неделя","недели","недель","неделю")},
    **{w: "month" for w in ("month","months","месяц","месяца","месяцев","месяцы")},
    **{w: "year" for w in ("year","years","год","года","годов","годы","лет")},
    **{w: "tonne" for w in ("tonne","tonnes","ton","tons","тонна","тонны","тонн","тонну")},
    **{w: "thousand" for w in ("thousand","thousands","тысяча","тысячи","тысяч","тысячу")},
    **{w: "million" for w in ("million","millions","миллион","миллиона","миллионов","миллионы")},
    **{w: "billion" for w in ("billion","billions","миллиард","миллиарда","миллиардов","миллиарды")},
    **{w: "trillion" for w in ("trillion","trillions","триллион","триллиона","триллионов")},
    **{w: "celsius" for w in ("celsius","цельсия","цельсию")},
    **{w: "fahrenheit" for w in ("fahrenheit","фаренгейта","фаренгейту")},
    **{w: "m" for w in ("метр","метра","метров","метрам","метрах","метром","метре","метры")},
    **{w: "mark" for w in ("марка","марки","марок","маркам","марках","маркой","марку","марке")},
    **{w: "knot" for w in ("узел","узла","узлов","узлы","узлам","узлах","узлом","узле")},
    **{w: "count" for w in ("раз","раза","разов","разам")},
    # Word forms of currency/measure units (2026-12-16): only the
    # abbreviations were canon, so "10 euros" on "10 dollars",
    # "10 meters" on "10 feet", "10 kilograms" on "10 pounds" and
    # RU рублей/фунтов/килограммов/граммов swaps CONFIRMED tier-1.
    **{w: "eur" for w in ("euro","euros")},
    **{w: "usd" for w in ("dollar","dollars","доллар","доллара","долларов")},
    **{w: "rub" for w in ("ruble","rubles","rouble","roubles",
                          "рубль","рубля","рублей")},
    **{w: "pound" for w in ("pound","pounds","фунт","фунта","фунтов")},
    **{w: "m" for w in ("meter","meters","metre","metres")},
    **{w: "foot" for w in ("foot","feet","фут","фута","футов")},
    **{w: "kg" for w in ("kilogram","kilograms",
                         "килограмм","килограмма","килограммов")},
    **{w: "g" for w in ("gram","grams","грамм","грамма","граммов")},    # Seventh-wave units (2026-12-16): next ring of currency/measure
    # words was not canon, so yen/yuan, watts/volts, hectares/acres,
    # bytes/bits, decades/centuries swaps CONFIRMED tier-1.
    **{w: "yen" for w in ("yen","иена","иены","иен")},
    **{w: "yuan" for w in ("yuan","юань","юаня","юаней")},
    **{w: "franc" for w in ("franc","francs","франк","франка","франков")},
    **{w: "krona" for w in ("krona","kronor","крона","кроны","крон")},
    **{w: "zloty" for w in ("zloty","злотый","злотых")},
    **{w: "hryvnia" for w in ("hryvnia","hryvnias","гривна","гривны","гривен")},
    **{w: "tenge" for w in ("tenge","тенге")},
    **{w: "cent" for w in ("cent","cents","цент","цента","центов")},
    **{w: "kopeck" for w in ("kopeck","kopecks","копейка","копейки","копеек")},
    **{w: "lira" for w in ("lira","liras","лира","лиры","лир")},
    **{w: "rupee" for w in ("rupee","rupees","рупия","рупии","рупий")},
    **{w: "peso" for w in ("peso","pesos","песо")},
    **{w: "watt" for w in ("watt","watts","ватт","ватта")},
    **{w: "kilowatt" for w in ("kilowatt","kilowatts","киловатт","киловатта")},
    **{w: "megawatt" for w in ("megawatt","megawatts","мегаватт","мегаватта")},
    **{w: "volt" for w in ("volt","volts","вольт","вольта")},
    **{w: "ampere" for w in ("ampere","amperes","ампер","ампера")},
    **{w: "hectare" for w in ("hectare","hectares","гектар","гектара","гектаров")},
    **{w: "acre" for w in ("acre","acres","акр","акра","акров")},
    **{w: "byte" for w in ("byte","bytes","байт","байта","байтов")},
    **{w: "bit" for w in ("bit","bits","бит","бита","битов")},
    **{w: "kilobyte" for w in ("kilobyte","kilobytes","килобайт","килобайта")},
    **{w: "megabyte" for w in ("megabyte","megabytes","мегабайт","мегабайта")},
    **{w: "gigabyte" for w in ("gigabyte","gigabytes","гигабайт","гигабайта")},
    **{w: "terabyte" for w in ("terabyte","terabytes","терабайт","терабайта")},
    **{w: "permille" for w in ("permille","промилле")},
    **{w: "decade" for w in ("decade","decades","десятилетие","десятилетия","десятилетий")},
    **{w: "century" for w in ("century","centuries","веков")},
    **{w: "night" for w in ("night","nights","ночь","ночи","ночей")},
    **{w: "milligram" for w in ("milligram","milligrams","миллиграмм","миллиграмма","миллиграммов")},
    **{w: "ounce" for w in ("ounce","ounces","унция","унции","унций")},
    **{w: "inch" for w in ("inch","inches","дюйм","дюйма","дюймов")},
    **{w: "yard" for w in ("yard","yards","ярд","ярда","ярдов")},
    **{w: "knot" for w in ("knot","knots")},
    **{w: "millilitre" for w in ("millilitre","millilitres","milliliter","milliliters","миллилитр","миллилитра","миллилитров")},
    **{w: "calorie" for w in ("calorie","calories","калория","калории","калорий")},
    # Eighth-wave units (2026-12-16): dinars/dirhams, pints/barrels,
    # newtons/joules, pascals/bars, kelvin, frames, pages/chapters,
    # floors/rooms, seats/rows, pairs/pieces, fortnights and lire
    # swaps CONFIRMED tier-1. EN spring/stone stay excluded
    # (source/material polysemy broke honest neighbours).
    **{w: "dinar" for w in ("dinar","dinars","динар","динара","динаров")},
    **{w: "dirham" for w in ("dirham","dirhams","дирхам","дирхама","дирхамов")},
    **{w: "pint" for w in ("pint","pints","пинта","пинты","пинт")},
    **{w: "barrel" for w in ("barrel","barrels","баррель","барреля","баррелей")},
    **{w: "newton" for w in ("newton","newtons","ньютон","ньютона","ньютонов")},
    **{w: "joule" for w in ("joule","joules","джоуль","джоуля","джоулей")},
    **{w: "pascal" for w in ("pascal","pascals","паскаль","паскаля","паскалей")},
    **{w: "bar" for w in ("bar","bars","бар","бара","баров")},
    **{w: "kelvin" for w in ("kelvin","кельвин","кельвина","кельвинов")},
    **{w: "frame" for w in ("frame","frames","кадр","кадра","кадров")},
    **{w: "page" for w in ("page","pages","страница","страницы","страниц")},
    **{w: "chapter" for w in ("chapter","chapters","глава","главы","глав")},
    **{w: "volume" for w in ("volume","volumes","том","тома","томов")},
    **{w: "floor" for w in ("floor","floors","этаж","этажа","этажей")},
    **{w: "room" for w in ("room","rooms","комната","комнаты","комнат")},
    **{w: "seat" for w in ("seat","seats","место","места","мест")},
    **{w: "row" for w in ("row","rows","ряд","ряда","рядов")},
    **{w: "pair" for w in ("pair","pairs","пара","пары","пар")},
    **{w: "piece" for w in ("piece","pieces","штука","штуки","штук")},
    **{w: "fortnight" for w in ("fortnight","fortnights")},
    **{w: "lira" for w in ("lire",)},
    **{w: "hundred" for w in ("hundreds","сотня","сотни","сотен")},
}

_ALPHA_UNIT_ALT = (
    r"usd|eur|rub|gbp|долл|евро|руб|"
    r"euros?|dollars?|rubles?|roubles?|pounds?|"
    r"доллар(?:ов|а)?|рубл(?:ей|я|ь)|фунт(?:ов|а)?|"
    r"meters?|metres?|feet|foot|фут(?:ов|а)?|"
    r"kilograms?|килограмм(?:ов|а)?|grams?|грамм(?:ов|а)?|"
    r"kilometres?|kilometers?|километр(?:ов|а|ы)?|miles?|мил(?:я|и|ь|ю)|"
    r"centimetres?|centimeters?|сантиметр(?:ов|а)?|"
    r"millimetres?|millimeters?|миллиметр(?:ов|а)?|"
    r"litres?|liters?|литр(?:ов|а|ы)?|gallons?|галлон(?:ов|а)?|"
    r"seconds?|secs?|секунд(?:а|ы|у)?|minutes?|mins?|минут(?:а|ы|у)?|"
    r"hours?|час(?:ов|а|ы)?|days?|день|дня|дней|дни|"
    r"weeks?|недел(?:я|и|ь|ю)|months?|месяц(?:ев|а|ы)?|"
    r"years?|год(?:ов|а|ы)?|лет|tonnes?|tons?|тонн(?:а|ы|у)?|"
    r"thousands?|тысяч(?:а|и|у)?|millions?|миллион(?:ов|а|ы)?|"
    r"billions?|миллиард(?:ов|а|ы)?|trillions?|триллион(?:ов|а)?|"
    r"celsius|fahrenheit|цельси(?:я|ю)|фаренгейт(?:а|у)|"
    r"percent|процент(?:ов|а|ы)?|"
    r"yen|yuan|francs?|krona|kronor|zloty|hryvnias?|tenge|cents?|"
    r"kopecks?|liras?|rupees?|pesos?|watts?|kilowatts?|megawatts?|"
    r"volts?|amperes?|hectares?|acres?|bytes?|bits?|kilobytes?|"
    r"megabytes?|gigabytes?|terabytes?|permille|decades?|century|"
    r"centuries|nights?|milligrams?|ounces?|inch|inches|yards?|"
    r"knots?|millilitres?|milliliters?|calories|calorie|"
    r"иен(?:а|ы)?|юан(?:ь|я|ей)|франк(?:ов|а)?|крон(?:а|ы)?|"
    r"злот(?:ый|ых)|грив(?:на|ны|ен)|тенге|цент(?:ов|а)?|"
    r"копе(?:йка|йки|ек)|лир(?:а|ы)?|рупи(?:я|и|й)|песо|"
    r"ватт(?:а)?|киловатт(?:а)?|мегаватт(?:а)?|вольт(?:а)?|ампер(?:а)?|"
    r"гектар(?:ов|а)?|акр(?:ов|а)?|байт(?:ов|а)?|бит(?:ов|а)?|"
    r"килобайт(?:а)?|мегабайт(?:а)?|гигабайт(?:а)?|терабайт(?:а)?|"
    r"промилле|десятилети(?:е|я|й)|веков|ноч(?:ь|и|ей)|"
    r"миллиграмм(?:ов|а)?|унци(?:я|и|й)|дюйм(?:ов|а)?|ярд(?:ов|а)?|"
    r"миллилитр(?:ов|а)?|калори(?:я|и|й)|"
    r"dinars?|dirhams?|pints?|barrels?|newtons?|joules?|pascals?|"
    r"bars?|kelvin|frames?|pages?|chapters?|volumes?|floors?|rooms?|"
    r"seats?|rows?|pairs?|pieces?|fortnights?|lire|hundreds|"
    r"динар(?:ов|а)?|дирхам(?:ов|а)?|пинт(?:а|ы)?|баррел(?:ей|я|ь)|"
    r"ньютон(?:ов|а)?|джоул(?:ей|я|ь)|паскал(?:ей|я|ь)|бар(?:ов|а)?|"
    r"кельвин(?:ов|а)?|кадр(?:ов|а)?|страниц(?:а|ы)?|глав(?:а|ы)?|"
    r"том(?:ов|а)?|этаж(?:ей|а)?|комнат(?:а|ы)?|мест(?:а|о)?|"
    r"ряд(?:ов|а)?|пар(?:а|ы)?|штук(?:а|и)?|сот(?:ен|ни|ня)|"
    r"км|km|см|cm|мм|mm|"
    r"кг|kg|мг|mg|гр|г|g|"
    r"кб|kb|мб|mb|гб|gb|тб|tb|"
    r"мс|ms|токен(?:ов|а|ы)?|token(?:s)?|"
    r"метр(?:ов|ам|ах|ом|а|е|ы)?|марк(?:ам|ах|ой|а|и|у|е)|марок|"
    r"уз(?:ел|ла|лов|лы|лам|лах|лом|ле)|раз(?:ов|ам|а)?"
)
_SYM_CURRENCY = r"[$€₽£]"
_NUM_PAT = r"\d+(?:[.,]\d+)?"
_NUM_END = r"(?!(?:\d|[.,]\d))"

_PAIR_PREFIX_RE = re.compile(
    rf"(?<![A-Za-zА-Яа-яЁё\d])(?P<sign>-)?(?P<unit>{_SYM_CURRENCY})\s*(?P<num>{_NUM_PAT}){_NUM_END}"
)
_PAIR_SUFFIX_SYM_RE = re.compile(
    rf"(?<![A-Za-zА-Яа-яЁё\d.,])(?P<sign>-)?(?P<num>{_NUM_PAT})\s*(?P<unit>{_SYM_CURRENCY}|%)"
)
_PAIR_SUFFIX_ALPHA_RE = re.compile(
    rf"(?<![A-Za-zА-Яа-яЁё\d.,])(?P<sign>-)?(?P<num>{_NUM_PAT})\s*"
    rf"(?P<unit>{_ALPHA_UNIT_ALT})(?![A-Za-zА-Яа-яЁё])",
    re.IGNORECASE,
)
# Standalone alpha units are found by token lookup in _UNIT_CANON
# during the word pass in extract_critical, not by scanning this
# alternation over the whole text (the scan dominated extract cost).
_STANDALONE_UNIT_SYM_RE = re.compile(rf"(?P<unit>{_SYM_CURRENCY}|%)")
_BARE_NUM_RE = re.compile(
    rf"(?<![A-Za-zА-Яа-яЁё\d_-])(?P<sign>-)?(?P<num>{_NUM_PAT})(?![A-Za-zА-Яа-яЁё\d_-]|[.,]\d)"
)

# Clock times are critical tokens of their own: "12:30 a.m." confirmed an
# answer saying "12:30 p.m." (and a bare "12:30" confirmed an invented
# "p.m."), because only the bare numbers 12/30 were compared. The am/pm
# marker stays part of the token, so adding or dropping it abstains.
_TIME_RE = re.compile(
    r"(?<!\d)(?P<h>[01]?\d|2[0-3]):(?P<m>[0-5]\d)(?::(?P<s>[0-5]\d))?"
    r"(?:\s*(?P<ampm>a\.m\.|p\.m\.|am|pm)(?![A-Za-z]))?",
    re.IGNORECASE,
)

# Comparators flip meaning while every number stays put: "at least 100"
# confirmed "at most 100", "более 100" confirmed "менее 100", "only Velan"
# confirmed "Velan and Karif" (only dropped). до/после/свыше/over/under/
# about are deliberately excluded: too common in prose to abstain on,
# and a comparator invented in the answer is the NLI tier's
# contradiction signal, not a tier-1 block.
_COMPARATOR_RE = re.compile(
    r"(?<!\w)("
    r"at\s+least|at\s+most|more\s+than|less\s+than|fewer\s+than|"
    # Numeric-anchored bounds/approximations (2026-12-17): bare
    # about/around/up to stay excluded as prose, but "about 5" /
    # "up to 5" / «около 5» confirmed the exact widened "5" — and
    # spelled-out "about five" / «около пяти» did the same, so the
    # anchor accepts number words (EN + RU case forms) too.
    r"up\s+to(?=\s+(?:\d|a\s+|an\s+)?(?:\d|one|two|three|four|five|"
    r"six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|"
    r"million|billion|dozen|half)(?!\w))|"
    r"about(?=\s+(?:\d|a\s+|an\s+)?(?:\d|one|two|three|four|five|"
    r"six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|"
    r"million|billion|dozen|half)(?!\w))|"
    r"around(?=\s+(?:\d|a\s+|an\s+)?(?:\d|one|two|three|four|five|"
    r"six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|"
    r"million|billion|dozen|half)(?!\w))|"
    r"roughly(?=\s+(?:\d|a\s+|an\s+)?(?:\d|one|two|three|four|five|"
    r"six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|"
    r"million|billion|dozen|half)(?!\w))|"
    r"около(?=\s+(?:\d|одного|одной|двух|трёх|трех|четырёх|четырех|"
    r"пяти|шести|семи|восьми|девяти|десяти|одиннадцати|двенадцати|"
    r"тринадцати|четырнадцати|пятнадцати|шестнадцати|семнадцати|"
    r"восемнадцати|девятнадцати|двадцати|тридцати|сорока|пятидесяти|"
    r"шестидесяти|семидесяти|восьмидесяти|девяноста|ста|сотни|"
    r"двухсот|трёхсот|трехсот|тысячи|тысяч|миллиона|миллионов|"
    r"половины|дюжины)(?!\w))|"
    r"only|exactly|approximately|nearly|almost|before|after|"
    r"не\s+менее|не\s+более|более|менее|только|ровно|"
    r"примерно|почти|раньше|позже|минимум|максимум"
    r")(?!\w)",
    re.IGNORECASE,
)
_COMPARATOR_CANON = {
    "не менее": "at_least", "at least": "at_least", "минимум": "at_least",
    "не более": "at_most", "at most": "at_most", "максимум": "at_most",
    "более": "more", "more than": "more",
    "менее": "less", "less than": "less", "fewer than": "less",
    "только": "only", "ровно": "exactly",
    "примерно": "approx", "approximately": "approx",
    "up to": "at_most", "about": "approx", "around": "approx",
    "roughly": "approx", "около": "approx",
    "почти": "nearly", "nearly": "nearly", "almost": "nearly",
    "раньше": "before", "позже": "after",
}

# Month/weekday names: "1 December" confirmed "1 January" (same numbers,
# high stem overlap). "may" is excluded (modal verb), as is bare "march"
# verb risk kept: capitalised month use dominates in dated claims and a
# dropped/changed weekday abstaining is the safe direction.
_MONTH_WORDS = {
    **{w: i for i, w in enumerate(
        ("january", "february", "march", "april", "june", "july",
         "august", "september", "october", "november", "december"),
        start=1)},
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH_WORDS.update({
    w: i for i, forms in enumerate((
        ("январь", "января", "январе"), ("февраль", "февраля", "феврале"),
        ("март", "марта", "марте"), ("апрель", "апреля", "апреле"),
        ("май", "мая", "мае"), ("июнь", "июня", "июне"),
        ("июль", "июля", "июле"), ("август", "августа", "августе"),
        ("сентябрь", "сентября", "сентябре"),
        ("октябрь", "октября", "октябре"),
        ("ноябрь", "ноября", "ноябре"), ("декабрь", "декабря", "декабре"),
    ), start=1) for w in forms
})
# Fix the English enumeration offset: may (5) is omitted above, so
# june..december were numbered 5..11; shift them back.
for _w in ("june", "july", "august", "september", "october",
           "november", "december"):
    _MONTH_WORDS[_w] += 1
del _w
_WEEKDAY_WORDS = {
    **{w: i for i, w in enumerate(
        ("monday", "tuesday", "wednesday", "thursday", "friday",
         "saturday", "sunday"))},
    **{w: i for i, forms in enumerate((
        ("понедельник", "понедельника"), ("вторник", "вторника"),
        ("среда", "среду", "среды"), ("четверг", "четверга"),
        ("пятница", "пятницу", "пятницы"),
        ("суббота", "субботу", "субботы"),
        ("воскресенье", "воскресенья"),
    )) for w in forms},
}
# One token pass + dict lookups for calendar/number words: a giant
# alternation regex rescanned every word boundary (~26ms on 10k chars).
# Mark-aware tokenisation via core.text_utils.word_tokens: a bare
# [^\W\d_]+ split "fi\u0301ve"/"Ma\u0301rch" into fragments, so the
# number/month word never reached the critical-token check and a
# Mn-split "five" confirmed plain "six" (probe 2026-12-16).
# Words of plain ASCII/Cyrillic letters carry no mark to strip;
# anything else (accented Latin, Indic, Thai) pays the NFD check.
_MARK_BEARING_WORD = re.compile(r"[^\x00-\x7f\u0400-\u04ff]")

# Number words: "five people" confirmed "six people", "пять человек"
# confirmed "шесть человек" — no digit ever reached the number check.
# one/один are excluded (pronoun/determiner use would abstain on prose).
_NUMBER_WORDS = {
    "zero": 0, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
    "ноль": 0, "нуль": 0, "два": 2, "две": 2, "двух": 2, "три": 3,
    "трёх": 3, "трех": 3, "четыре": 4, "четырёх": 4, "четырех": 4,
    "пять": 5, "пяти": 5, "шесть": 6, "шести": 6, "семь": 7, "семи": 7,
    "восемь": 8, "восьми": 8, "девять": 9, "девяти": 9, "десять": 10,
    "десяти": 10, "одиннадцать": 11, "двенадцать": 12, "тринадцать": 13,
    "четырнадцать": 14, "пятнадцать": 15, "шестнадцать": 16,
    "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80,
    "девяносто": 90, "сто": 100,
    # A dozen is exactly twelve: it confirmed both 10 and 12
    # evidence because no digit ever reached the number check.
    "dozen": 12, "дюжина": 12, "дюжины": 12, "дюжину": 12,
}



# Direction/antonym axes flip meaning while every digit stays put:
# "price rose to 100" confirmed "price fell to 100", "north of the
# station" confirmed "south", "bought" confirmed "sold", "must"
# confirmed "may" (18/26 probed flips CONFIRMED, 2026-12-16). Each
# axis pole is a critical token: a flip or an invented direction is
# not a subset of the source, and dropping every direction abstains
# like comparators. Synonyms share a pole (rose/increased/вырос), so
# honest rewording still confirms. over/under stay excluded as bare
# prose (see comparators) and count only against a number
# ("over 100" vs "under 100"), handled in extract_critical.
_DIRECTION_WORDS = {
    **{w: "dir:up" for w in (
        "rose", "rise", "rises", "risen", "rising", "increased",
        "increase", "increases", "grew", "grow", "grows", "growth",
        "вырос", "выросла", "выросли", "выросло", "рост", "роста",
        "увеличился", "увеличилась", "увеличились", "увеличилось",
        "увеличение", "повысился", "повысилась", "поднялся",
        "поднялась")},
    **{w: "dir:down" for w in (
        "fell", "fall", "falls", "fallen", "falling", "decreased",
        "decrease", "decreases", "declined", "decline", "dropped",
        "drop", "упал", "упала", "упали", "упало", "падение",
        "падения", "снизился", "снизилась", "снизились", "снижение",
        "уменьшился", "уменьшилась", "уменьшились", "опустился",
        "опустилась")},
    **{w: "dir:north" for w in (
        "north", "northern", "север", "севера", "севере", "севернее",
        "северный", "северная", "северное")},
    **{w: "dir:south" for w in (
        "south", "southern", "юг", "юга", "юге", "южнее", "южный",
        "южная", "южное")},
    **{w: "dir:east" for w in (
        "east", "eastern", "восток", "востока", "востоке",
        "восточнее", "восточный", "восточная")},
    **{w: "dir:west" for w in (
        "west", "western", "запад", "запада", "западе", "западнее",
        "западный", "западная")},
    **{w: "dir:left" for w in (
        "left", "слева", "левый", "левая", "левое", "налево")},
    **{w: "dir:right" for w in (
        "right", "справа", "правый", "правая", "правое", "направо")},
    **{w: "dir:above" for w in ("above", "выше")},
    **{w: "dir:below" for w in ("below", "ниже")},
    **{w: "dir:buy" for w in (
        "bought", "buy", "buys", "купил", "купила", "купили",
        "покупает", "покупка", "покупки")},
    **{w: "dir:sell" for w in (
        "sold", "sell", "sells", "продал", "продала", "продали",
        "продает", "продаёт", "продажа", "продажи")},
    **{w: "dir:open" for w in (
        "open", "opened", "открыт", "открыта", "открыты", "открыто",
        "открыл", "открыла")},
    **{w: "dir:closed" for w in (
        "closed", "close", "закрыт", "закрыта", "закрыты", "закрыто",
        "закрыл", "закрыла")},
    **{w: "dir:first" for w in (
        "first", "первый", "первая", "первое", "первым", "первой")},
    **{w: "dir:last" for w in (
        "last", "последний", "последняя", "последнее", "последним",
        "последней")},
    **{w: "dir:tomorrow" for w in ("tomorrow", "завтра")},
    **{w: "dir:yesterday" for w in ("yesterday", "вчера")},
    **{w: "dir:half" for w in ("half", "половина", "половины")},
    **{w: "dir:double" for w in ("double", "doubled", "twice", "дважды", "вдвое")},
    **{w: "dir:older" for w in ("older", "старше", "старший", "старшая")},
    **{w: "dir:younger" for w in (
        "younger", "младше", "младший", "младшая")},
    **{w: "dir:inside" for w in ("inside", "внутри")},
    **{w: "dir:outside" for w in ("outside", "снаружи")},
    **{w: "dir:must" for w in (
        "must", "shall", "должен", "должна", "должны", "обязан",
        "обязана", "обязаны")},
    **{w: "dir:may" for w in ("may", "можно", "разрешено", "разрешена")},
    # Second-wave axes (2026-12-16): permission,
    # obligation, inclusion, pass/fail, presence, early/late,
    # added/removed and alive/dead flipped just as silently.
    # Allowed shares the may pole and required the must pole, so
    # honest synonyms confirm; the opposite poles are their own.
    **{w: "dir:must" for w in (
        "required", "mandatory", "обязательно", "обязателен",
        "обязательна", "обязательны")},
    **{w: "dir:may" for w in (
        "allowed", "permitted", "допустимо", "разрешен")},
    **{w: "dir:forbidden" for w in (
        "forbidden", "prohibited", "banned", "запрещено",
        "запрещена", "запрещен", "запрещены")},
    **{w: "dir:optional" for w in (
        "optional", "необязательно", "необязателен",
        "необязательна", "необязательны")},
    **{w: "dir:included" for w in (
        "included", "includes", "включено", "включена", "включен",
        "включены")},
    **{w: "dir:excluded" for w in (
        "excluded", "excludes", "исключено", "исключена",
        "исключен", "исключены")},
    **{w: "dir:passed" for w in (
        "passed", "pass", "сдан", "сдана", "сданы", "пройден",
        "пройдена")},
    **{w: "dir:failed" for w in (
        "failed", "fail", "провален", "провалена", "провалены",
        "провалил", "провалила")},
    **{w: "dir:present" for w in (
        "present", "присутствует", "присутствуют",
        "присутствовал", "присутствовала")},
    **{w: "dir:absent" for w in (
        "absent", "отсутствует", "отсутствуют", "отсутствовал",
        "отсутствовала")},
    **{w: "dir:early" for w in ("early", "рано")},
    **{w: "dir:late" for w in ("late", "поздно")},
    **{w: "dir:added" for w in (
        "added", "добавлен", "добавлена", "добавлено",
        "добавлены")},
    **{w: "dir:removed" for w in (
        "removed", "удален", "удалена", "удалено", "удалены")},
    **{w: "dir:alive" for w in ("alive", "жив", "жива", "живы")},
    **{w: "dir:dead" for w in (
        "dead", "мертв", "мертва", "мертвы", "погиб", "погибла")},    # Third-wave axes (2026-12-16): everywhere/nowhere, win/lose,
    # accept/reject, valid/invalid, available/unavailable,
    # online/offline, active/inactive, legal/illegal,
    # guilty/innocent, sent/received, entered/exited,
    # started/finished, gave/took, arrived/departed,
    # income/expense, profit/loss and the quantifier poles
    # everyone/everything/both vs nobody/nothing/neither flipped
    # just as silently (tier-1 lacked the quantifier poles too).
    **{w: "dir:everywhere" for w in ("everywhere", "везде", "повсюду")},
    **{w: "dir:nowhere" for w in ("nowhere", "нигде")},
    **{w: "dir:won" for w in (
        "won", "win", "wins", "winning", "victory",
        "выиграл", "выиграла", "выиграли", "выиграло", "победа",
        "победы", "победил", "победила", "победили")},
    **{w: "dir:lost" for w in (
        "lost", "lose", "loses", "losing", "defeat",
        "проиграл", "проиграла", "проиграли", "проиграло",
        "поражение", "поражения")},
    **{w: "dir:accepted" for w in (
        "accepted", "accept", "accepts",
        "принято", "принят", "принята", "приняты")},
    **{w: "dir:rejected" for w in (
        "rejected", "reject", "rejects",
        "отклонено", "отклонен", "отклонена", "отклонены")},
    **{w: "dir:valid" for w in (
        "valid", "действителен", "действительна", "действительны")},
    **{w: "dir:invalid" for w in (
        "invalid", "недействителен", "недействительна",
        "недействительны")},
    **{w: "dir:available" for w in (
        "available", "доступен", "доступна", "доступны", "доступно")},
    **{w: "dir:unavailable" for w in (
        "unavailable", "недоступен", "недоступна", "недоступны",
        "недоступно")},
    **{w: "dir:online" for w in ("online", "онлайн")},
    **{w: "dir:offline" for w in ("offline", "офлайн", "оффлайн")},
    **{w: "dir:active" for w in (
        "active", "активен", "активна", "активны")},
    **{w: "dir:inactive" for w in (
        "inactive", "неактивен", "неактивна", "неактивны")},
    **{w: "dir:legal" for w in (
        "legal", "законно", "законен", "законна", "законны")},
    **{w: "dir:illegal" for w in (
        "illegal", "незаконно", "незаконен", "незаконна",
        "незаконны")},
    **{w: "dir:guilty" for w in (
        "guilty", "виновен", "виновна", "виновны")},
    **{w: "dir:innocent" for w in (
        "innocent", "невиновен", "невиновна", "невиновны")},
    **{w: "dir:sent" for w in (
        "sent", "send", "sends",
        "отправлено", "отправлен", "отправлена", "отправлены")},
    **{w: "dir:received" for w in (
        "received", "receive", "receives",
        "получено", "получен", "получена", "получены")},
    **{w: "dir:entered" for w in (
        "entered", "enter", "enters",
        "вошел", "вошла", "вошли", "вошло")},
    **{w: "dir:exited" for w in (
        "exited", "exit", "exits",
        "вышел", "вышла", "вышли", "вышло")},
    **{w: "dir:started" for w in (
        "started", "began", "begin", "begins",
        "начался", "началась", "началось", "начались")},
    **{w: "dir:finished" for w in (
        "finished", "ended",
        "закончился", "закончилась", "закончилось", "закончились",
        "завершился", "завершилась", "завершились")},
    **{w: "dir:gave" for w in (
        "gave", "give", "gives", "дал", "дала", "дали", "дало")},
    **{w: "dir:took" for w in (
        "took", "take", "takes", "взял", "взяла", "взяли", "взяло")},
    **{w: "dir:arrived" for w in (
        "arrived", "arrive", "arrives",
        "прибыл", "прибыла", "прибыли", "прибыло")},
    **{w: "dir:departed" for w in (
        "departed", "depart", "departs",
        "уехал", "уехала", "уехали", "уехало",
        "отбыл", "отбыла", "отбыли")},
    **{w: "dir:income" for w in (
        "income", "доход", "дохода", "доходы", "доходов")},
    **{w: "dir:expense" for w in (
        "expense", "expenses", "расход", "расхода", "расходы",
        "расходов")},
    **{w: "dir:profit" for w in (
        "profit", "profits", "прибыль", "прибыли")},
    **{w: "dir:loss" for w in (
        "loss", "losses", "убыток", "убытка", "убытки", "убытков")},
    **{w: "quant:all" for w in (
        "everyone", "everybody", "everything")},
    **{w: "quant:none" for w in (
        "nobody", "noone", "nothing", "neither",
        "никто", "никого", "ничто", "ничего")},
    **{w: "quant:both" for w in ("both", "оба", "обе", "обоих")},
    # Fourth-wave axes (2026-12-16): public/private, visible/hidden,
    # known/unknown, safe/dangerous, correct/wrong,
    # possible/impossible, permanent/temporary, local/remote,
    # domestic/foreign, internal/external, upper/lower,
    # import/export, hired/fired, promoted/demoted,
    # supported/opposed, positive/negative, paid/unpaid,
    # published/unpublished, signed/unsigned, complete/incomplete,
    # full/empty, asleep/awake, employed/unemployed,
    # morning/evening, summer/winter, maximum/minimum,
    # borrowed/lent, deposited/withdrew, locked/unlocked,
    # connected/disconnected and enabled/disabled flipped just as
    # silently in every layer (71/101 probed cases CONFIRMED).
    # always/never, true/false, approved/denied already abstain
    # through the negation layer and are not duplicated.
    **{w: "dir:public" for w in (
        "public", "публичный", "публичная", "публичные", "публичны",
        "публично")},
    **{w: "dir:private" for w in (
        "private", "privately", "частный", "частная", "частные",
        "частны")},
    **{w: "dir:visible" for w in (
        "visible", "видимый", "видимая", "видимые", "видимы",
        "видима")},
    **{w: "dir:hidden" for w in (
        "hidden", "invisible", "скрытый", "скрытая", "скрытые",
        "скрыты", "скрыто", "невидимый", "невидимая", "невидимые",
        "невидимы")},
    **{w: "dir:known" for w in (
        "known", "известен", "известна", "известны", "известный",
        "известная", "известные")},
    **{w: "dir:unknown" for w in (
        "unknown", "неизвестен", "неизвестна", "неизвестны",
        "неизвестный", "неизвестная", "неизвестные")},
    **{w: "dir:safe" for w in (
        "safe", "безопасный", "безопасная", "безопасные",
        "безопасны", "безопасно")},
    **{w: "dir:dangerous" for w in (
        "dangerous", "опасный", "опасная", "опасные", "опасны",
        "опасно")},
    **{w: "dir:correct" for w in (
        "correct", "верен", "верна", "верны", "верно", "верный",
        "верная", "верные")},
    **{w: "dir:wrong" for w in (
        "wrong", "incorrect", "неверен", "неверна", "неверны",
        "неверно", "неверный", "неверная", "неверные")},
    **{w: "dir:possible" for w in (
        "possible", "возможно", "возможный", "возможная",
        "возможные", "возможен", "возможна", "возможны")},
    **{w: "dir:impossible" for w in (
        "impossible", "невозможно", "невозможный", "невозможная",
        "невозможные", "невозможен", "невозможна", "невозможны")},
    **{w: "dir:permanent" for w in (
        "permanent", "permanently", "постоянный", "постоянная",
        "постоянные", "постоянны", "постоянно")},
    **{w: "dir:temporary" for w in (
        "temporary", "temporarily", "временный", "временная",
        "временные", "временны", "временно")},
    **{w: "dir:local" for w in (
        "local", "locally", "местный", "местная", "местные",
        "локальный", "локальная", "локальные", "локально")},
    **{w: "dir:remote" for w in (
        "remote", "remotely", "дистанционный", "дистанционная",
        "дистанционные", "дистанционно")},
    **{w: "dir:domestic" for w in (
        "domestic", "отечественный", "отечественная",
        "отечественные")},
    **{w: "dir:foreign" for w in (
        "foreign", "иностранный", "иностранная", "иностранные",
        "зарубежный", "зарубежная", "зарубежные")},
    **{w: "dir:internal" for w in (
        "internal", "internally", "внутренний", "внутренняя",
        "внутренние", "внутренне")},
    **{w: "dir:external" for w in (
        "external", "externally", "внешний", "внешняя", "внешние",
        "внешне")},
    **{w: "dir:upper" for w in (
        "upper", "верхний", "верхняя", "верхние")},
    **{w: "dir:lower" for w in (
        "lower", "нижний", "нижняя", "нижние")},
    **{w: "dir:import" for w in (
        "import", "imports", "imported", "импорт", "импорта",
        "импорты")},
    **{w: "dir:export" for w in (
        "export", "exports", "exported", "экспорт", "экспорта",
        "экспорты")},
    **{w: "dir:hired" for w in (
        "hired", "hire", "hires", "нанят", "нанята", "наняты",
        "нанято")},
    **{w: "dir:fired" for w in (
        "fired", "fire", "fires", "уволен", "уволена", "уволены",
        "уволено")},
    **{w: "dir:promoted" for w in ("promoted", "promote", "promotes")},
    **{w: "dir:demoted" for w in ("demoted", "demote", "demotes")},
    **{w: "dir:supported" for w in (
        "supported", "support", "supports", "поддержан",
        "поддержана", "поддержаны", "поддержано")},
    **{w: "dir:opposed" for w in ("opposed", "oppose", "opposes")},
    **{w: "dir:positive" for w in (
        "positive", "положительный", "положительная",
        "положительные", "положителен", "положительна",
        "положительны", "положительно")},
    **{w: "dir:negative" for w in (
        "negative", "отрицательный", "отрицательная",
        "отрицательные", "отрицателен", "отрицательна",
        "отрицательны", "отрицательно")},
    **{w: "dir:paid" for w in (
        "paid", "оплачен", "оплачена", "оплачены", "оплачено")},
    **{w: "dir:unpaid" for w in (
        "unpaid", "неоплачен", "неоплачена", "неоплачены",
        "неоплачено")},
    **{w: "dir:published" for w in (
        "published", "publish", "publishes", "опубликован",
        "опубликована", "опубликованы", "опубликовано")},
    **{w: "dir:unpublished" for w in (
        "unpublished", "неопубликован", "неопубликована",
        "неопубликованы", "неопубликовано")},
    **{w: "dir:signed" for w in (
        "signed", "подписан", "подписана", "подписаны",
        "подписано")},
    **{w: "dir:unsigned" for w in (
        "unsigned", "неподписан", "неподписана", "неподписаны",
        "неподписано")},
    **{w: "dir:complete" for w in (
        "complete", "completed", "завершен", "завершена",
        "завершены", "завершено")},
    **{w: "dir:incomplete" for w in (
        "incomplete", "незавершен", "незавершена", "незавершены",
        "незавершено")},
    **{w: "dir:full" for w in (
        "full", "заполнен", "заполнена", "заполнены", "заполнено")},
    **{w: "dir:empty" for w in (
        "empty", "пуст", "пуста", "пусты", "пусто", "пустой",
        "пустая", "пустые")},
    **{w: "dir:asleep" for w in ("asleep", "спит", "спят")},
    **{w: "dir:awake" for w in (
        "awake", "бодрствует", "бодрствуют")},
    **{w: "dir:employed" for w in (
        "employed", "трудоустроен", "трудоустроена",
        "трудоустроены")},
    **{w: "dir:unemployed" for w in (
        "unemployed", "безработный", "безработная", "безработные",
        "безработен", "безработна", "безработны")},
    **{w: "dir:morning" for w in ("morning", "утро", "утром")},
    **{w: "dir:evening" for w in ("evening", "вечер", "вечером")},
    **{w: "dir:summer" for w in ("summer", "лето", "летом")},
    **{w: "dir:winter" for w in ("winter", "зима", "зимой")},
    **{w: "dir:maximum" for w in (
        "maximum", "максимум", "максимальный", "максимальная",
        "максимальные")},
    **{w: "dir:minimum" for w in (
        "minimum", "минимум", "минимальный", "минимальная",
        "минимальные")},
    **{w: "dir:borrowed" for w in ("borrowed", "borrow", "borrows")},
    **{w: "dir:lent" for w in ("lent", "lend", "lends")},
    **{w: "dir:deposited" for w in (
        "deposited", "deposit", "deposits")},
    **{w: "dir:withdrew" for w in (
        "withdrew", "withdraw", "withdraws", "withdrawn")},
    **{w: "dir:locked" for w in (
        "locked", "заблокирован", "заблокирована",
        "заблокированы", "заблокировано")},
    **{w: "dir:unlocked" for w in (
        "unlocked", "разблокирован", "разблокирована",
        "разблокированы", "разблокировано")},
    **{w: "dir:connected" for w in (
        "connected", "подключен", "подключена", "подключены",
        "подключено")},
    **{w: "dir:disconnected" for w in (
        "disconnected", "отключен", "отключена", "отключены",
        "отключено")},
    **{w: "dir:enabled" for w in (
        "enabled", "активирован", "активирована", "активированы",
        "активировано")},
    **{w: "dir:disabled" for w in (
        "disabled", "деактивирован", "деактивирована",
        "деактивированы", "деактивировано")},
    # Fifth-wave axes (2026-12-16): role/gender nouns (men/women,
    # fathers/mothers, teachers/students, doctors/patients,
    # employers/employees, ancestors/descendants, kings/queens)
    # and quality poles (hot/cold, fast/slow, heavy/light,
    # strong/weak, rich/poor, happy/sad, married/single,
    # free/occupied, clean/dirty, wet/dry, hard/soft, loud/quiet,
    # bright/dark, day/night, sick/healthy, new/old,
    # expensive/cheap, easy/difficult, simple/complex,
    # major/minor, senior/junior, big/small, young/old) flipped
    # just as silently (49/49 probed cases CONFIRMED in at least
    # one layer; tier-1 confirmed every noun swap).
    **{w: "dir:men" for w in (
        "men", "man", "мужчин", "мужчины", "мужчина")},
    **{w: "dir:women" for w in (
        "women", "woman", "женщин", "женщины", "женщина")},
    **{w: "dir:fathers" for w in ("fathers", "father", "отцов", "отцы")},
    **{w: "dir:mothers" for w in (
        "mothers", "mother", "матерей", "матери")},
    **{w: "dir:sons" for w in ("sons", "son", "сыновей", "сыновья")},
    **{w: "dir:daughters" for w in (
        "daughters", "daughter", "дочерей", "дочери")},
    **{w: "dir:brothers" for w in (
        "brothers", "brother", "братьев", "братья")},
    **{w: "dir:sisters" for w in (
        "sisters", "sister", "сестер", "сестры")},
    **{w: "dir:husbands" for w in (
        "husbands", "husband", "мужей", "мужья")},
    **{w: "dir:wives" for w in ("wives", "wife", "жен", "жены")},
    **{w: "dir:teachers" for w in (
        "teachers", "teacher", "учителей", "учителя")},
    **{w: "dir:students" for w in (
        "students", "student", "учеников", "ученики",
        "студентов", "студенты")},
    **{w: "dir:doctors" for w in (
        "doctors", "doctor", "врачей", "врачи")},
    **{w: "dir:patients" for w in (
        "patients", "patient", "пациентов", "пациенты")},
    **{w: "dir:employers" for w in (
        "employers", "employer", "работодателей", "работодатели")},
    **{w: "dir:employees" for w in (
        "employees", "employee", "сотрудников", "сотрудники")},
    **{w: "dir:buyers" for w in (
        "buyers", "buyer", "покупателей", "покупатели")},
    **{w: "dir:sellers" for w in (
        "sellers", "seller", "продавцов", "продавцы")},
    **{w: "dir:senders" for w in (
        "senders", "sender", "отправителей", "отправители")},
    **{w: "dir:recipients" for w in (
        "recipients", "recipient", "получателей", "получатели")},
    **{w: "dir:authors" for w in (
        "authors", "author", "авторов", "авторы")},
    **{w: "dir:readers" for w in (
        "readers", "reader", "читателей", "читатели")},
    **{w: "dir:owners" for w in (
        "owners", "owner", "владельцев", "владельцы")},
    **{w: "dir:tenants" for w in (
        "tenants", "tenant", "арендаторов", "арендаторы")},
    **{w: "dir:leaders" for w in (
        "leaders", "leader", "лидеров", "лидеры")},
    **{w: "dir:followers" for w in (
        "followers", "follower", "последователей", "последователи")},
    **{w: "dir:ancestors" for w in (
        "ancestors", "ancestor", "предков", "предки")},
    **{w: "dir:descendants" for w in (
        "descendants", "descendant", "потомков", "потомки")},
    **{w: "dir:kings" for w in ("kings", "king", "королей", "короли")},
    **{w: "dir:queens" for w in (
        "queens", "queen", "королев", "королевы")},
    **{w: "dir:boys" for w in ("boys", "boy", "мальчиков", "мальчики")},
    **{w: "dir:girls" for w in (
        "girls", "girl", "девочек", "девочки")},
    **{w: "dir:male" for w in ("males", "male", "мужской", "мужские")},
    **{w: "dir:female" for w in (
        "females", "female", "женский", "женские")},
    **{w: "dir:parents" for w in (
        "parents", "parent", "родителей", "родители")},
    **{w: "dir:children" for w in (
        "children", "child", "детей", "дети")},
    **{w: "dir:hot" for w in (
        "hot", "горячие", "горячий", "горячая", "горячо")},
    **{w: "dir:cold" for w in (
        "cold", "холодные", "холодный", "холодная", "холодно")},
    **{w: "dir:fast" for w in (
        "fast", "быстрые", "быстрый", "быстрая", "быстро")},
    **{w: "dir:slow" for w in (
        "slow", "медленные", "медленный", "медленная", "медленно")},
    **{w: "dir:heavy" for w in (
        "heavy", "тяжелые", "тяжелый", "тяжелая")},
    **{w: "dir:light" for w in (
        "light", "легкие", "легкий", "легкая")},
    **{w: "dir:strong" for w in (
        "strong", "сильные", "сильный", "сильная")},
    **{w: "dir:weak" for w in (
        "weak", "слабые", "слабый", "слабая")},
    **{w: "dir:rich" for w in (
        "rich", "богатые", "богатый", "богатая")},
    **{w: "dir:poor" for w in (
        "poor", "бедные", "бедный", "бедная")},
    **{w: "dir:happy" for w in (
        "happy", "счастливые", "счастливый", "счастливая")},
    **{w: "dir:sad" for w in (
        "sad", "грустные", "грустный", "грустная")},
    **{w: "dir:married" for w in (
        "married", "женаты", "женат", "замужем")},
    **{w: "dir:single" for w in (
        "single", "холосты", "холост", "холостые")},
    **{w: "dir:free" for w in (
        "free", "свободные", "свободный", "свободная", "свободны")},
    **{w: "dir:occupied" for w in (
        "occupied", "занятые", "занятый", "занятая", "заняты")},
    **{w: "dir:clean" for w in (
        "clean", "чистые", "чистый", "чистая")},
    **{w: "dir:dirty" for w in (
        "dirty", "грязные", "грязный", "грязная")},
    **{w: "dir:wet" for w in (
        "wet", "мокрые", "мокрый", "мокрая")},
    **{w: "dir:dry" for w in (
        "dry", "сухие", "сухой", "сухая")},
    **{w: "dir:hard" for w in (
        "hard", "твердые", "твердый", "твердая")},
    **{w: "dir:soft" for w in (
        "soft", "мягкие", "мягкий", "мягкая")},
    **{w: "dir:loud" for w in (
        "loud", "громкие", "громкий", "громкая", "громко")},
    **{w: "dir:quiet" for w in (
        "quiet", "тихие", "тихий", "тихая", "тихо")},
    **{w: "dir:bright" for w in (
        "bright", "яркие", "яркий", "яркая", "ярко")},
    **{w: "dir:dark" for w in (
        "dark", "темные", "темный", "темная", "темно")},
    **{w: "dir:day" for w in ("day", "день", "днем")},
    **{w: "dir:night" for w in ("night", "ночь", "ночью")},
    **{w: "dir:sick" for w in (
        "sick", "больные", "больной", "больная", "больны")},
    **{w: "dir:healthy" for w in (
        "healthy", "здоровые", "здоровый", "здоровая", "здоровы")},
    **{w: "dir:new" for w in (
        "new", "новые", "новый", "новая", "новое")},
    **{w: "dir:old" for w in (
        "old", "старые", "старый", "старая", "старое")},
    **{w: "dir:expensive" for w in (
        "expensive", "дорогие", "дорогой", "дорогая", "дорого")},
    **{w: "dir:cheap" for w in (
        "cheap", "дешевые", "дешевый", "дешевая", "дешево")},
    **{w: "dir:easy" for w in (
        "easy", "легко")},
    **{w: "dir:difficult" for w in (
        "difficult", "трудные", "трудный", "трудная", "трудно",
        "сложные", "сложный", "сложная", "сложно")},
    **{w: "dir:simple" for w in (
        "simple", "простые", "простой", "простая", "просто")},
    **{w: "dir:complex" for w in ("complex",)},
    **{w: "dir:major" for w in (
        "major", "крупные", "крупный", "крупная")},
    **{w: "dir:minor" for w in (
        "minor", "мелкие", "мелкий", "мелкая")},
    **{w: "dir:senior" for w in ("senior", "старшие")},
    **{w: "dir:junior" for w in ("junior", "младшие")},
    **{w: "dir:big" for w in (
        "big", "большие", "большой", "большая")},
    **{w: "dir:small" for w in (
        "small", "маленькие", "маленький", "маленькая")},
    **{w: "dir:young" for w in (
        "young", "молодые", "молодой", "молодая")},
    # Sixth-wave axes (2026-12-16), synced with answer_verifier:
    # tier-1 lagged the quantifier/before-after vocabulary ("all 10"
    # on "some 10", "все/каждый" on "некоторые", RU после on до
    # CONFIRMED) and both layers lacked frequency/superlative poles
    # (always/sometimes, earliest/latest, highest/lowest,
    # best/worst, всегда/иногда, первые/последние, лучшие/худшие).
    **{w: "quant:all" for w in (
        "all", "every", "each", "все", "всё", "всех", "каждый",
        "каждая", "каждое")},
    **{w: "quant:some" for w in (
        "some", "several", "некоторые", "некоторых", "несколько",
        "нескольких")},
    **{w: "dir:before" for w in ("before",)},
    **{w: "dir:after" for w in ("after", "после")},
    **{w: "unit:pct_points" for w in (
        "percentage", "points", "процентных", "процентный",
        "процентного", "пунктов", "пункта", "пункты")},
    **{w: "dir:always" for w in ("always", "всегда")},
    **{w: "dir:sometimes" for w in ("sometimes", "иногда")},
    **{w: "dir:often" for w in ("often", "часто")},
    **{w: "dir:rarely" for w in ("rarely", "редко")},
    **{w: "dir:earliest" for w in ("earliest",)},
    **{w: "dir:latest" for w in ("latest",)},
    **{w: "dir:highest" for w in ("highest",)},
    **{w: "dir:lowest" for w in ("lowest",)},
    **{w: "dir:best" for w in (
        "best", "лучшие", "лучший", "лучшая", "лучшее", "лучших",
        "лучшим")},
    **{w: "dir:worst" for w in (
        "worst", "худшие", "худший", "худшая", "худшее", "худших",
        "худшим")},
    **{w: "dir:first" for w in ("первые", "первых", "первыми")},
    **{w: "dir:last" for w in ("последние", "последних", "последними")},    # Seventh-wave axes/units (2026-12-16): comparatives, period
    # frequency, majority/many/few and the next ring of currency/
    # measure units flipped or dropped silently ("10 yen" on
    # "10 yuan", "10 watts" on "10 volts", "daily" on "weekly",
    # "bigger" on "smaller", "большинство" on "меньшинство";
    # dropped "10 tenge/cents/permille" on bare "10" confirmed too).
    # RU раньше/позже and выше/ниже stay with the outdated/bound
    # layers (earlier regression), EN earlier/later are poles here.
    **{w: "dir:often" for w in ("frequently",)},
    **{w: "dir:rarely" for w in ("seldom",)},
    # mainly/в основном: degree qualifier with no pole at all, so
    # "works mainly in adults" confirmed the widened "works in
    # adults" (probe 2026-12-17). основном alone is the token of
    # «в основном»; dropping it abstains, the safe direction.
    **{w: "dir:usually" for w in (
        "usually", "mostly", "mainly", "predominantly", "chiefly",
        "обычно", "преимущественно", "основном")},
    **{w: "dir:hourly" for w in ("hourly", "ежечасно")},
    **{w: "dir:daily" for w in ("daily", "ежедневно")},
    **{w: "dir:weekly" for w in ("weekly", "еженедельно")},
    **{w: "dir:monthly" for w in ("monthly", "ежемесячно")},
    **{w: "dir:yearly" for w in ("annually", "yearly", "ежегодно")},
    **{w: "quant:majority" for w in (
        "majority", "большинство", "большинства", "большинством",
        "большинстве")},
    **{w: "quant:minority" for w in (
        "minority", "меньшинство", "меньшинства", "меньшинством",
        "меньшинстве")},
    # Scope qualifiers (2026-12-17): exception/condition words had no
    # critical token at all, so "works after meals except in
    # children" confirmed the widened "works after meals" whenever
    # another direction token survived the extract.
    **{w: "scope:exception" for w in (
        "except", "excluding", "кроме", "исключая", "исключением")},
    **{w: "scope:condition" for w in ("unless", "если")},
    # Degree/temporal/model/attribution qualifiers (2026-12-17):
    # "improved slightly/significantly/initially/temporarily",
    # "in mice / in vitro, recovered" and "arguably improves" all
    # confirmed the widened bare claim, masked by surviving "after"
    # (probe 8/14). scope:* poles must match exactly (see _scope).
    **{w: "scope:degree_small" for w in (
        "slightly", "marginally", "modestly", "немного",
        "незначительно")},
    **{w: "scope:degree_large" for w in (
        "significantly", "substantially", "considerably", "markedly",
        "значительно", "существенно")},
    **{w: "scope:temporal_limit" for w in (
        "initially", "transiently", "первоначально", "изначально")},
    **{w: "scope:model" for w in (
        "mice", "rats", "vitro", "vivo", "мышах", "крысах")},
    **{w: "scope:attribution" for w in (
        "arguably", "allegedly", "reportedly", "supposedly",
        "reputedly", "якобы")},
    # Evidence-status / route / dose / population qualifiers
    # (2026-12-17): "preliminary results", "pilot study", "taken
    # orally", "at high doses", "in elderly/pregnant patients" all
    # confirmed the widened bare claim, masked by surviving "after"
    # (probe 12/12 with average/population drops below).
    **{w: "scope:preliminary" for w in (
        "preliminary", "pilot", "exploratory", "предварительные",
        "предварительный", "предварительно", "пилотное",
        "пилотный", "пилотном", "пилот", "пилота",
        "пилотного")},
    **{w: "scope:route" for w in (
        "orally", "intravenously", "topically", "subcutaneously",
        "перорально", "внутривенно", "подкожно")},
    **{w: "scope:dose" for w in (
        "dose", "doses", "доза", "дозы", "дозах", "дозе",
        "дозировке")},
    **{w: "scope:population" for w in (
        "elderly", "pregnant", "пожилые", "пожилых", "беременные",
        "беременных")},
    # Combination/severity/baseline/study-design/duration
    # qualifiers (2026-12-17): "works in combination with aspirin",
    # "in severe cases", "improved versus placebo", "in an
    # observational/subgroup analysis", "works short-term" all
    # confirmed the widened bare claim, masked by surviving
    # "after" (probe 10/20; causal/significance drops already
    # abstained). "term" is the token of short-term/long-term
    # after hyphen splitting; dropping it abstains fail-closed.
    **{w: "scope:combination" for w in (
        "combination", "combined", "комбинации", "сочетании",
        "совместно")},
    **{w: "scope:severity" for w in (
        "severe", "mild", "moderate", "тяжёлых", "тяжелых",
        "тяжёлой", "тяжелой", "лёгких", "легких")},
    **{w: "scope:baseline" for w in (
        "versus", "vs", "placebo", "compared", "сравнению",
        "плацебо")},
    **{w: "scope:study_design" for w in (
        "observational", "retrospective", "subgroup",
        "наблюдательном", "ретроспективном", "подгруппе",
        "подгруппы")},
    **{w: "scope:duration" for w in (
        "term", "краткосрочно", "долгосрочно", "краткосрочный",
        "долгосрочный")},
    # Route/population/setting/regimen qualifiers (2026-12-17):
    # "works when inhaled / on an empty stomach / in adolescents /
    # in renal or hepatic impairment / in inpatients or
    # outpatients / in chronic cases / as adjunctive therapy or
    # monotherapy / preventively / symptomatic relief / as
    # first-line therapy / in hospital or at home / in diabetic
    # patients or smokers / nocturnal symptoms" all confirmed the
    # widened bare claim, masked by surviving "after" (probe
    # 22/28; fasting/натощак, low/high-dose, tablet and
    # breastfeeding already abstained). Generic stomach/line/
    # hospital/home follow the term/dose/part precedent: dropping
    # them abstains fail-closed, exact kept text still confirms.
    # EN acute already had the dir:acute pole; it joined the
    # exact-scope set in _scope instead of a second dict entry.
    **{w: "scope:route" for w in (
        "inhaled", "ингаляции", "ингаляционно", "ингаляция")},
    **{w: "scope:fasting" for w in ("stomach",)},
    **{w: "scope:population" for w in (
        "adolescents", "diabetic", "diabetics", "smokers",
        "renal", "hepatic", "impairment",
        "подростков", "подростки", "диабетиков", "курильщиков",
        "почечной", "печёночной", "печеночной")},
    **{w: "scope:setting" for w in (
        "inpatients", "outpatients", "hospital", "home",
        "стационаре", "стационар", "амбулаторно", "больнице",
        "дома")},
    **{w: "scope:course" for w in (
        "chronic", "хронических", "хроническом", "хронические",
        "острых", "остром", "острые")},
    **{w: "scope:regimen" for w in (
        "adjunctive", "monotherapy", "preventively",
        "prophylactically", "symptomatic", "line",
        "профилактически", "симптоматически", "монотерапии",
        "монотерапия")},
    **{w: "scope:nocturnal" for w in (
        "nocturnal", "ночные", "ночных", "ночной")},
    # Restrictor/hedge qualifiers (2026-12-17): "partially/fully
    # recovered", "presumably real", "in theory/principle, on
    # paper", "generally/typically/normally/occasionally works",
    # "works in part / once", "transient benefit" all confirmed
    # the widened bare claim, masked by surviving "after"
    # (probe 16/30; only/только, at least, may/might/probably
    # already abstained). Generic tokens part/paper/principle
    # follow the term/dose/pilot precedent: dropping them
    # abstains fail-closed, exact kept text still confirms.
    **{w: "scope:partial" for w in (
        "partially", "partly", "part", "частично")},
    **{w: "scope:complete_degree" for w in (
        "fully", "completely", "entirely", "полностью")},
    **{w: "scope:attribution" for w in ("presumably",)},
    **{w: "scope:theoretical" for w in (
        "theoretically", "principle", "paper",
        "теоретически", "принципе", "бумаге")},
    **{w: "scope:habitual" for w in (
        "generally", "typically", "normally", "occasionally")},
    **{w: "scope:once" for w in ("once", "однократно")},
    **{w: "scope:transient" for w in (
        "transient", "временным", "временной", "временное")},
    # Estimate/analysis-condition qualifiers (2026-12-17):
    # "estimated/projected/simulated effect", "adjusted/unadjusted/
    # crude effect", "improved in responders / per protocol",
    # "works when fasting", "single/repeated dosing", "under
    # laboratory conditions / in silico", "anecdotal reports",
    # "unpublished data" all confirmed the widened bare claim,
    # masked by surviving "after" (probe 22/24; hypothetical and
    # ex vivo already abstained). Generic "protocol" follows the
    # term/dose/pilot precedent. EN single/unpublished already had
    # dir:* poles; those joined the exact-scope set instead.
    **{w: "scope:estimate" for w in (
        "estimated", "projected", "simulated", "расчётный",
        "расчетный", "расчётного", "расчетного", "оценочный",
        "оценочного", "прогнозируемый", "смоделированный")},
    **{w: "scope:adjusted" for w in (
        "adjusted", "unadjusted", "crude", "скорректированный",
        "скорректированного", "нескорректированный")},
    **{w: "scope:analysis_population" for w in (
        "responders", "protocol", "респондеров", "протоколу")},
    **{w: "scope:fasting" for w in ("fasting", "натощак")},
    **{w: "scope:regimen" for w in (
        "repeated", "однократная", "однократной", "повторный",
        "повторное", "повторном")},
    **{w: "scope:laboratory" for w in (
        "laboratory", "silico", "лабораторных", "лабораторные",
        "лабораторной")},
    **{w: "scope:anecdotal" for w in ("anecdotal",)},
    **{w: "scope:unpublished" for w in (
        "неопубликованные", "неопубликованных")},
    # Conditional/adjusted/responder qualifiers (2026-12-17):
    # "if taken daily / provided that / assuming adherence /
    # subject to approval, works", RU «с поправкой на возраст»,
    # «у ответивших пациентов» confirmed the widened bare claim,
    # masked by surviving "after" (probe 6/18; will/expected/
    # estimated/adjusted EN/responders EN/если already abstained).
    # "subject to approval" is caught via dir:approved joining
    # the exact-scope set in _scope (approval already had that
    # pole; a second dict entry would be overridden).
    **{w: "scope:condition" for w in (
        "if", "provided", "assuming", "условии",
        "предполагая", "допуская", "одобрения")},
    **{w: "scope:adjusted" for w in (
        "поправкой", "поправки", "поправку")},
    **{w: "scope:analysis_population" for w in (
        "ответивших", "ответившие", "ответившим")},
    # Endpoint/supervision/subgroup qualifiers (2026-12-17):
    # "improved the surrogate/secondary/primary endpoint",
    # "self-reported pain", "clinically meaningful relief",
    # "works under supervision / unsupervised / with good
    # adherence / in infants/newborns/toddlers/volunteers" and RU
    # equivalents all confirmed the widened bare claim, masked by
    # surviving "after" (probe 24/26; invented qualifiers already
    # abstained). Generic "reported/meaningful/healthy" follow the
    # term/dose/part precedent: dropping them abstains fail-closed,
    # exact kept text still confirms. EN boys/girls already had
    # dir:* poles; those joined the exact-scope set in _scope.
    **{w: "scope:endpoint" for w in (
        "surrogate",
        "biomarker", "суррогатную", "суррогатная", "вторичную",
        "вторичная", "первичную", "первичная")},
    **{w: "scope:self_reported" for w in (
        "reported", "meaningful", "clinically")},
    **{w: "scope:supervision" for w in (
        "supervision", "supervised", "unsupervised", "adherence",
        "compliance", "наблюдением", "наблюдения",
        "приверженности")},
    **{w: "scope:population" for w in (
        "infants", "infant", "newborns", "newborn", "toddlers",
        "toddler", "volunteers", "volunteer", "healthy",
        "младенцев", "младенцы", "новорождённых",
        "новорожденных", "новорождённые", "добровольцев",
        "добровольцы", "здоровых", "здоровые")},
    # Hearsay/appearance/formal/near-total qualifiers
    # (2026-12-17): "apparently/seemingly/ostensibly/anecdotally
    # works", "nominally/technically/formally works", "virtually/
    # practically all improved", "largely/primarily/essentially/
    # basically works", "in general / on the whole works" and RU
    # «по слухам/по сообщениям/по-видимому/видимо/формально/
    # номинально/практически все/в целом/в общем/главным образом/
    # по сути/фактически» all confirmed the widened bare claim,
    # masked by surviving "after" (probe 28/36; reportedly/
    # allegedly/supposedly/якобы/almost/nearly/mostly/почти
    # already abstained). Generic whole/образом/сути/главным
    # follow the term/dose/part precedent. EN general already
    # had the dir:general pole; it joined the exact-scope set
    # in _scope instead of a second dict entry.
    **{w: "scope:attribution" for w in (
        "apparently", "seemingly", "ostensibly", "anecdotally",
        "слухам", "сообщениям", "видимому", "видимо", "яко")},
    **{w: "scope:formal" for w in (
        "nominally", "technically", "formally",
        "формально", "номинально")},
    **{w: "scope:near_total" for w in (
        "virtually", "practically", "практически")},
    **{w: "scope:predominantly" for w in (
        "largely", "primarily", "essentially", "basically",
        "главным", "образом", "сути", "фактически")},
    **{w: "scope:overall" for w in (
        "whole", "целом", "общем")},
    # Study-design/blinding/analysis/formulation qualifiers
    # (2026-12-17): "works in a double-blind/open-label/
    # randomized/crossover/multicenter trial", "in the
    # intention-to-treat/post-hoc/interim/prespecified
    # analysis", "the extended-/immediate-release/biosimilar
    # drug works", "works twice daily / blinded / unblinded"
    # and RU «в двойном слепом/открытом/рандомизированном
    # исследовании», «один раз в день» all confirmed the
    # widened bare claim, masked by surviving "after" (probe
    # 20/28 twice; placebo-controlled/single-arm/single-center/
    # per-protocol/once daily/loading dose and invented
    # qualifiers already abstained). Hyphen splitting makes
    # blind/label/intention/post/hoc/release the operative
    # tokens; generic label/release/immediate/extended/один
    # follow the term/dose/part precedent: dropping them
    # abstains fail-closed, exact kept text still confirms.
    # EN double/twice and the frequency poles already had
    # dir:* poles; those joined the exact-scope set in
    # _scope instead of a second dict entry.
    **{w: "scope:blinding" for w in (
        "blind", "blinded", "unblinded", "label",
        "слепом", "слепое", "слепой", "открытом", "открытое")},
    **{w: "scope:study_design" for w in (
        "randomized", "randomised", "crossover",
        "multicenter", "multicentre",
        "рандомизированном", "рандомизированное",
        "рандомизированный", "рандомизированных")},
    **{w: "scope:analysis_population" for w in (
        "intention", "post", "hoc", "interim", "prespecified")},
    **{w: "scope:formulation" for w in (
        "extended", "immediate", "release", "biosimilar",
        "пролонгированный", "пролонгированного",
        "биосимиляр", "биоаналог")},
    **{w: "scope:regimen" for w in ("один",)},
    # Prospective/analysis-population/disease-state qualifiers
    # (2026-12-17): "works in a prospective cohort / in the
    # sensitivity analysis / in completers / in the as-treated
    # population / in refractory or treatment-naive patients /
    # after washout / in the run-in period / radiographically /
    # histologically / in metastatic disease / in relapsed
    # patients" and RU «у рефрактерных пациентов», «по
    # суррогатной конечной точке», «у пациентов с метастазами»
    # all confirmed the widened bare claim, masked by surviving
    # "after" (probe 16/22; retrospective/biomarker-positive/
    # surrogate EN/patient-reported/maximum tolerated already
    # abstained). Hyphen splitting makes treated/naive/run the
    # operative tokens; generic cohort/run/treated follow the
    # term/dose/part precedent: dropping them abstains
    # fail-closed, exact kept text still confirms. EN composite
    # already had the dir:composite pole; it joined the
    # exact-scope set in _scope instead of a second dict entry.
    **{w: "scope:study_design" for w in (
        "prospective", "cohort", "проспективном",
        "проспективное", "проспективный", "когорте",
        "когортном")},
    **{w: "scope:analysis_population" for w in (
        "sensitivity", "completers", "completer", "treated",
        "чувствительности", "завершивших", "завершившие")},
    **{w: "scope:population" for w in (
        "refractory", "naive", "metastatic", "relapsed",
        "рефрактерных", "рефрактерные", "метастазами",
        "метастазов", "метастатических", "метастатические",
        "рецидивом", "рецидиве")},
    **{w: "scope:regimen" for w in ("washout", "run", "отмывки")},
    **{w: "scope:endpoint" for w in (
        "radiographically", "histologically", "суррогатной",
        "суррогатных", "рентгенологически",
        "гистологически")},
    # Therapy/stage/regulatory/model/reversibility qualifiers
    # (2026-12-17): "works in animals / in cell culture / for
    # compassionate use / under emergency authorization / in a
    # phase 1 trial / as adjuvant, neoadjuvant, maintenance,
    # induction or salvage therapy / in newly diagnosed or
    # fasted patients / in early- or late-stage, advanced or
    # localized disease / reversibly, irreversibly,
    # therapeutically, sex-specifically, by injection" and RU
    # equivalents all confirmed the widened bare claim, masked
    # by surviving "after" (probe 27/69 EN + 18/20 RU; in
    # vitro/vivo, mice/rats, off-label, first-line, metastatic,
    # severe/moderate and RU лёгких/натощак already abstained).
    # EN animals/permanently and mild already had poles
    # (dir:animal, dir:permanent, scope:severity overridden by
    # taste:mild below); animal/permanent joined the
    # exact-scope set in _scope and mild is re-asserted after
    # the taste row instead of second entries here.
    **{w: "scope:model" for w in (
        "culture", "культуре", "животных")},
    **{w: "scope:regulatory" for w in (
        "compassionate", "emergency", "authorization",
        "authorisation", "сострадания", "экстренному",
        "экстренного", "разрешению")},
    **{w: "scope:study_design" for w in (
        "phase", "фазы", "фазе", "фазу")},
    **{w: "scope:regimen" for w in (
        "salvage", "maintenance", "induction", "adjuvant",
        "neoadjuvant", "therapeutically",
        "адъювантная", "адъювантной", "неоадъювантная",
        "неоадъювантной", "поддерживающая", "поддерживающей",
        "индукционная", "индукционной", "терапевтически")},
    **{w: "scope:population" for w in (
        "diagnosed", "sex", "диагностированных",
        "диагностированные")},
    **{w: "scope:fasting" for w in ("fasted",)},
    **{w: "scope:route" for w in ("injection", "инъекции")},
    **{w: "scope:stage" for w in (
        "stage", "advanced", "localized", "localised",
        "стадии", "стадия", "стадию", "ранней", "поздней",
        "распространённом", "распространенном",
        "локализованном")},
    **{w: "scope:reversibility" for w in (
        "reversibly", "irreversibly", "обратимо",
        "необратимо")},
    # Finance/legal/offer/employment qualifiers (2026-12-17):
    # "returned 10 percent before fees/taxes, gross, net of
    # fees, per capita/share, annualized, compounded, in
    # nominal/real terms, excluding VAT, including shipping,
    # tax-/duty-/interest-/rent-/royalty-/commission-/
    # penalty-free, guaranteed, insured, while supplies last,
    # for a limited time, subject to availability, full-time,
    # remotely, on probation, seasonal" and RU equivalents all
    # confirmed the widened bare claim, masked by surviving
    # "after" (probe 40/47; inflation-adjusted, members/adults
    # only, part-time, temporary, без НДС, только для взрослых
    # already abstained). Hyphen splitting makes tax/duty/
    # interest/rent/royalty/commission/penalty/full the
    # operative tokens; generic share/interest/rent/duty/
    # commission/penalty follow the term/dose/part precedent:
    # dropping them abstains fail-closed, exact kept text
    # still confirms. EN gross/full/remotely/real already had
    # poles (dir:big German, dir:full, dir:remote, dir:real);
    # full/remote/real joined the exact-scope set in _scope
    # and gross is re-asserted after the German row below.
    # Geography here is a named list only; generic proper-noun
    # drop (Berlin/Anna/Google) remains open judgement.
    **{w: "scope:finance_basis" for w in (
        "fees", "fee", "taxes", "tax", "net", "capita",
        "share", "annualized", "annualised", "compounded",
        "nominal", "vat", "shipping", "duty", "interest",
        "rent", "royalty", "commission", "penalty",
        "налогов", "налога", "налог", "комиссий", "комиссии",
        "комиссию", "душу", "населения", "доставкой",
        "доставки", "ндс")},
    **{w: "scope:guarantee" for w in (
        "guaranteed", "insured", "refundable",
        "застрахован", "застрахована", "застрахованы",
        "гарантирован", "гарантирована", "гарантированы")},
    **{w: "scope:offer" for w in (
        "supplies", "limited", "availability")},
    **{w: "scope:employment" for w in (
        "probation", "seasonal", "удалённо", "удаленно",
        "испытательном", "испытательный", "сезонная",
        "сезонный", "сезонно")},
    **{w: "scope:geography" for w in (
        "germany", "canada", "eu", "германии", "германия",
        "канаде", "канада")},
    # Housing/education/age/schedule/intake qualifiers
    # (2026-12-17, probe 13/20): "course is accredited",
    # "rent 900 warm/cold", "flat is furnished", "children
    # under 12 / дети до 12 лет", "valid on weekdays / по
    # будням", "take with food / во время еды", "аренда с
    # отоплением" all confirmed the widened bare claim,
    # masked by surviving "after/после". dir:warm/cold/
    # weekday/weekend poles existed but narrowing allowed
    # the drop, so they joined the exact-scope set in
    # _scope; the rest are new scope:* poles. Age bound
    # rides on лет/aged tokens; bare EN under/over stays
    # a stopword (generic preposition, open judgement).
    **{w: "scope:accreditation" for w in (
        "accredited", "accreditation", "аккредитован",
        "аккредитована", "аккредитованы", "аккредитация",
        "аккредитации")},
    **{w: "scope:housing_terms" for w in (
        "furnished", "unfurnished", "heating",
        "отоплением", "отопления", "меблирована",
        "меблирован", "меблированные")},
    **{w: "scope:age_limit" for w in (
        "aged", "лет", "года", "годов")},
    **{w: "scope:schedule_days" for w in (
        "будням", "выходным", "буднях", "выходных")},
    **{w: "scope:intake_context" for w in (
        "food", "meals", "meal", "еды", "еду", "пищи",
        "пищу")},
    # Travel/food/tech qualifier drops (2026-12-17, probe
    # 30/30): "nonstop flight, checked/carry-on baggage,
    # vegan/gluten-free/organic meal, beta version,
    # transferable ticket, multiple-entry visa, ensuite/
    # shared room, hybrid job, in-person course,
    # rechargeable battery, waterproof watch" and RU
    # equivalents all confirmed the widened bare claim,
    # masked by surviving "after". Hyphen splitting makes
    # carry/gluten/entry/person the operative tokens;
    # generic checked/shared/beta follow the term/dose/part
    # precedent: dropping them abstains fail-closed, exact
    # kept text still confirms. EN online/offline/winter/
    # fresh/frozen/multiple and RU прямой already had dir:*
    # poles; those joined the exact-scope set in _scope
    # instead of second dict entries here.
    **{w: "scope:travel_terms" for w in (
        "nonstop", "checked", "carry", "transferable",
        "entry", "ensuite", "shared",
        "возвратный", "возвратная", "многократная",
        "многократный")},
    **{w: "scope:diet" for w in (
        "vegan", "vegetarian", "gluten", "organic",
        "веганское", "веганский", "вегетарианское",
        "органический", "органическая")},
    **{w: "scope:tech_release" for w in (
        "beta", "hybrid", "person", "rechargeable",
        "waterproof", "бета", "гибридная", "гибридный",
        "водонепроницаемые", "водонепроницаемый",
        "перезаряжаемая", "перезаряжаемый")},
    **{w: "quant:many" for w in ("many", "most", "многие", "многих")},
    **{w: "quant:few" for w in ("few", "немногие", "немногих")},
    **{w: "dir:bigger" for w in ("bigger", "larger")},
    **{w: "dir:smaller" for w in ("smaller",)},
    **{w: "dir:longer" for w in ("longer", "длиннее")},
    **{w: "dir:shorter" for w in ("shorter", "короче")},
    **{w: "dir:wider" for w in ("wider", "шире")},
    **{w: "dir:narrower" for w in ("narrower", "уже")},
    **{w: "dir:deeper" for w in ("deeper", "глубже")},
    **{w: "dir:shallower" for w in ("shallower", "мельче")},
    **{w: "dir:heavier" for w in ("heavier", "тяжелее")},
    **{w: "dir:lighter" for w in ("lighter", "легче")},
    **{w: "dir:hotter" for w in ("hotter", "warmer", "теплее", "жарче")},
    **{w: "dir:colder" for w in ("colder", "cooler", "холоднее")},
    **{w: "dir:richer" for w in ("richer", "богаче")},
    **{w: "dir:poorer" for w in ("poorer", "беднее")},
    **{w: "dir:stronger" for w in ("stronger", "сильнее")},
    **{w: "dir:weaker" for w in ("weaker", "слабее")},
    **{w: "dir:faster" for w in ("faster", "быстрее")},
    **{w: "dir:slower" for w in ("slower", "медленнее")},
    **{w: "dir:earlier" for w in ("earlier",)},
    **{w: "dir:later" for w in ("later",)},
    **{w: "dir:nearer" for w in ("nearer", "closer", "ближе")},
    **{w: "dir:farther" for w in ("farther", "further", "дальше")},
    **{w: "dir:better" for w in ("better", "лучше")},
    **{w: "dir:worse" for w in ("worse", "хуже")},
    **{w: "dir:cheaper" for w in ("cheaper", "дешевле")},
    **{w: "dir:pricier" for w in ("pricier", "дороже")},
    **{w: "dir:brighter" for w in ("brighter", "светлее")},
    **{w: "dir:darker" for w in ("darker", "темнее")},
    **{w: "dir:more" for w in ("больше",)},
    **{w: "dir:less" for w in ("меньше",)},
    **{w: "unit:yen" for w in (
        "yen", "иена", "иены", "иен")},
    **{w: "unit:yuan" for w in (
        "yuan", "юань", "юаня", "юаней")},
    **{w: "unit:franc" for w in (
        "franc", "francs", "франк", "франка", "франков")},
    **{w: "unit:krona" for w in (
        "krona", "kronor", "крона", "кроны", "крон")},
    **{w: "unit:zloty" for w in (
        "zloty", "злотый", "злотых")},
    **{w: "unit:hryvnia" for w in (
        "hryvnia", "hryvnias", "гривна", "гривны", "гривен")},
    **{w: "unit:tenge" for w in ("tenge", "тенге")},
    **{w: "unit:cent" for w in (
        "cent", "cents", "цент", "цента", "центов")},
    **{w: "unit:kopeck" for w in (
        "kopeck", "kopecks", "копейка", "копейки", "копеек")},
    **{w: "unit:lira" for w in (
        "lira", "liras", "лира", "лиры", "лир")},
    **{w: "unit:rupee" for w in (
        "rupee", "rupees", "рупия", "рупии", "рупий")},
    **{w: "unit:peso" for w in ("peso", "pesos", "песо")},
    **{w: "unit:watt" for w in (
        "watt", "watts", "ватт", "ватта")},
    **{w: "unit:kilowatt" for w in (
        "kilowatt", "kilowatts", "киловатт", "киловатта")},
    **{w: "unit:megawatt" for w in (
        "megawatt", "megawatts", "мегаватт", "мегаватта")},
    **{w: "unit:volt" for w in (
        "volt", "volts", "вольт", "вольта")},
    **{w: "unit:ampere" for w in (
        "ampere", "amperes", "ампер", "ампера")},
    **{w: "unit:hectare" for w in (
        "hectare", "hectares", "гектар", "гектара", "гектаров")},
    **{w: "unit:acre" for w in (
        "acre", "acres", "акр", "акра", "акров")},
    **{w: "unit:byte" for w in (
        "byte", "bytes", "байт", "байта", "байтов")},
    **{w: "unit:bit" for w in (
        "bit", "bits", "бит", "бита", "битов")},
    **{w: "unit:kilobyte" for w in (
        "kilobyte", "kilobytes", "килобайт", "килобайта")},
    **{w: "unit:megabyte" for w in (
        "megabyte", "megabytes", "мегабайт", "мегабайта")},
    **{w: "unit:gigabyte" for w in (
        "gigabyte", "gigabytes", "гигабайт", "гигабайта")},
    **{w: "unit:terabyte" for w in (
        "terabyte", "terabytes", "терабайт", "терабайта")},
    **{w: "unit:permille" for w in ("permille", "промилле")},
    **{w: "unit:decade" for w in (
        "decade", "decades", "десятилетие", "десятилетия",
        "десятилетий")},
    **{w: "unit:century" for w in (
        "century", "centuries", "веков")},
    **{w: "unit:night" for w in (
        "night", "nights", "ночь", "ночи", "ночей")},
    **{w: "unit:milligram" for w in (
        "milligram", "milligrams", "миллиграмм", "миллиграмма",
        "миллиграммов")},
    **{w: "unit:ounce" for w in (
        "ounce", "ounces", "унция", "унции", "унций")},
    **{w: "unit:inch" for w in (
        "inch", "inches", "дюйм", "дюйма", "дюймов")},
    **{w: "unit:yard" for w in (
        "yard", "yards", "ярд", "ярда", "ярдов")},
    **{w: "unit:knot" for w in (
        "knot", "knots", "узел", "узла", "узлов")},
    **{w: "unit:millilitre" for w in (
        "millilitre", "millilitres", "milliliter", "milliliters",
        "миллилитр", "миллилитра", "миллилитров")},
    **{w: "unit:calorie" for w in (
        "calorie", "calories", "калория", "калории", "калорий")},
    # Seventh-wave numeric forms (2026-12-16): dozen/quarter state an
    # exact quantity and minus/plus an exact sign, but none carried a
    # label -- "a dozen people and 5 dogs" confirmed "10 people and
    # 5 dogs", "minus 10" confirmed bare "10" in tier-1.
    **{w: "dir:dozen" for w in (
        "dozen", "дюжина", "дюжины", "дюжину", "дюжиной")},
    **{w: "dir:quarter" for w in (
        "quarter", "quarters", "четверть", "четверти")},
    **{w: "dir:minus" for w in ("minus", "минус")},
    **{w: "dir:plus" for w in ("plus", "плюс")},
    # Eighth-wave axes/units (2026-12-16): superlatives, weekdays and
    # bare months, spring/autumn, noon/midnight, front/back, degree/
    # certainty, sequence and the next ring of measure/count units
    # flipped or dropped silently ("biggest" on "smallest", "monday"
    # on "tuesday", "january" on "february" in derivation, "dinars"
    # on "dirhams", "likely" on "unlikely"). EN may/march stay
    # excluded (modal/verb); pure intensifiers very/очень are not
    # poles. Synced between answer_verifier and verifier.
    **{w: "dir:biggest" for w in (
        "biggest", "largest", "большийший", "наибольший")},
    **{w: "dir:smallest" for w in ("smallest", "наименьший")},
    **{w: "dir:oldest" for w in ("oldest", "старейший")},
    **{w: "dir:youngest" for w in ("youngest",)},
    **{w: "dir:nearest" for w in ("nearest", "ближайший")},
    **{w: "dir:farthest" for w in (
        "farthest", "furthest", "дальнейший")},
    **{w: "dir:fastest" for w in ("fastest", "быстрейший")},
    **{w: "dir:slowest" for w in ("slowest", "медленнейший")},
    **{w: "dir:strongest" for w in ("strongest", "сильнейший")},
    **{w: "dir:weakest" for w in ("weakest", "слабейший")},
    **{w: "dir:richest" for w in ("richest", "богатейший")},
    **{w: "dir:poorest" for w in ("poorest", "беднейший")},
    **{w: "dir:longest" for w in ("longest", "длиннейший")},
    **{w: "dir:shortest" for w in ("shortest", "кратчайший")},
    **{w: "dir:widest" for w in ("widest", "широчайший")},
    **{w: "dir:narrowest" for w in ("narrowest", "узчайший")},
    **{w: "dir:deepest" for w in ("deepest", "глубочайший")},
    **{w: "dir:shallowest" for w in ("shallowest",)},
    **{w: "dir:heaviest" for w in ("heaviest", "тяжелейший")},
    **{w: "dir:lightest" for w in ("lightest", "легчайший")},
    **{w: "dir:hottest" for w in ("hottest", "жарчайший")},
    **{w: "dir:coldest" for w in ("coldest", "холоднейший")},
    **{w: "dir:brightest" for w in ("brightest", "ярчайший")},
    **{w: "dir:darkest" for w in ("darkest", "темнейший")},
    **{w: "dir:cheapest" for w in ("cheapest", "дешевейший")},
    **{w: "dir:priciest" for w in ("priciest", "дорожайший")},
    **{w: "dir:tallest" for w in ("tallest", "высочайший")},
    **{w: "dir:lowest_ru" for w in ("низший",)},
    **{w: "dir:most_super" for w in ("самый", "наиболее")},
    **{w: "dir:least_super" for w in ("наименее", "least")},
    **{w: "cal:monday" for w in (
        "monday", "понедельник", "понедельника", "понедельнике")},
    **{w: "cal:tuesday" for w in ("tuesday", "вторник", "вторника")},
    **{w: "cal:wednesday" for w in ("wednesday", "среда", "среду")},
    **{w: "cal:thursday" for w in ("thursday", "четверг", "четверга")},
    **{w: "cal:friday" for w in ("friday", "пятница", "пятницу")},
    **{w: "cal:saturday" for w in ("saturday", "суббота", "субботу")},
    **{w: "cal:sunday" for w in (
        "sunday", "воскресенье", "воскресенья")},
    **{w: "cal:january" for w in ("january", "январь", "января")},
    **{w: "cal:february" for w in ("february", "февраль", "февраля")},
    **{w: "cal:march_ru" for w in ("март", "марта")},
    **{w: "cal:april" for w in ("april", "апрель", "апреля")},
    **{w: "cal:may_ru" for w in ("май", "мая")},
    **{w: "cal:june" for w in ("june", "июнь", "июня")},
    **{w: "cal:july" for w in ("july", "июль", "июля")},
    **{w: "cal:august" for w in ("august", "август", "августа")},
    **{w: "cal:september" for w in (
        "september", "сентябрь", "сентября")},
    **{w: "cal:october" for w in ("october", "октябрь", "октября")},
    **{w: "cal:november" for w in ("november", "ноябрь", "ноября")},
    **{w: "cal:december" for w in ("december", "декабрь", "декабря")},
    **{w: "dir:spring" for w in ("весна", "весной", "весны")},
    **{w: "dir:autumn" for w in (
        "autumn", "осень", "осенью", "осени")},
    **{w: "dir:noon" for w in ("noon", "полдень")},
    **{w: "dir:midnight" for w in ("midnight", "полночь")},
    **{w: "dir:above_ru" for w in ("сверху",)},
    **{w: "dir:below_ru" for w in ("снизу",)},
    **{w: "dir:front" for w in ("front", "спереди")},
    **{w: "dir:back" for w in ("back", "сзади")},
    **{w: "dir:extremely" for w in ("extremely", "крайне")},
    **{w: "dir:barely" for w in ("barely", "слегка")},
    **{w: "dir:almost" for w in ("almost", "почти")},
    **{w: "dir:hardly" for w in ("hardly",)},
    **{w: "dir:exactly" for w in ("exactly", "точно", "ровно")},
    **{w: "dir:approximately" for w in (
        "approximately", "roughly", "примерно")},
    **{w: "dir:likely" for w in ("likely", "вероятно")},
    **{w: "dir:unlikely" for w in ("unlikely", "невероятно")},
    **{w: "dir:initial" for w in ("initial", "начальный", "начальная")},
    **{w: "dir:final" for w in ("final", "конечный", "конечная")},
    # Attribute/qualifier poles (2026-12-16): tier-1 lexical overlap
    # confirmed funding on budget, dated on funding and indicative
    # on definitive/plain -- alpha+number+euros already cleared the
    # 0.5 overlap bar.  Own poles reuse the direction rule (never
    # flip, invent or vanish); the same word both sides confirms.
    **{w: "dir:funding" for w in ("funding", "funded")},
    **{w: "dir:dated" for w in ("dated",)},
    **{w: "dir:indicative" for w in ("indicative",)},
    **{w: "dir:definitive" for w in ("definitive",)},
    **{w: "dir:beginning" for w in (
        "beginning", "начало", "старт", "start")},
    **{w: "dir:ending" for w in (
        "ending", "конец", "финиш", "finish")},
    **{w: "unit:dinar" for w in (
        "dinar", "dinars", "динар", "динара", "динаров")},
    **{w: "unit:dirham" for w in (
        "dirham", "dirhams", "дирхам", "дирхама", "дирхамов")},
    **{w: "unit:pint" for w in (
        "pint", "pints", "пинта", "пинты", "пинт")},
    **{w: "unit:barrel" for w in (
        "barrel", "barrels", "баррель", "барреля", "баррелей")},
    **{w: "unit:newton" for w in (
        "newton", "newtons", "ньютон", "ньютона", "ньютонов")},
    **{w: "unit:joule" for w in (
        "joule", "joules", "джоуль", "джоуля", "джоулей")},
    **{w: "unit:pascal" for w in (
        "pascal", "pascals", "паскаль", "паскаля", "паскалей")},
    **{w: "unit:bar" for w in ("bar", "bars", "бар", "бара", "баров")},
    **{w: "unit:kelvin" for w in (
        "kelvin", "кельвин", "кельвина", "кельвинов")},
    **{w: "unit:celsius" for w in ("celsius", "цельсия", "цельсию")},
    **{w: "unit:fahrenheit" for w in (
        "fahrenheit", "фаренгейта", "фаренгейту")},
    **{w: "unit:frame" for w in (
        "frame", "frames", "кадр", "кадра", "кадров")},
    **{w: "unit:second" for w in (
        "second", "seconds", "sec", "secs", "секунда", "секунды", "секунд", "сек")},
    **{w: "unit:page" for w in (
        "page", "pages", "страница", "страницы", "страниц")},
    **{w: "unit:chapter" for w in (
        "chapter", "chapters", "глава", "главы", "глав")},
    **{w: "unit:volume" for w in (
        "volume", "volumes", "том", "тома", "томов")},
    **{w: "unit:floor" for w in (
        "floor", "floors", "этаж", "этажа", "этажей")},
    **{w: "unit:room" for w in (
        "room", "rooms", "комната", "комнаты", "комнат")},
    **{w: "unit:seat" for w in (
        "seat", "seats", "место", "места", "мест")},
    **{w: "unit:row" for w in ("row", "rows", "ряд", "ряда", "рядов")},
    **{w: "unit:pair" for w in ("pair", "pairs", "пара", "пары", "пар")},
    **{w: "unit:piece" for w in (
        "piece", "pieces", "штука", "штуки", "штук")},
    **{w: "unit:dozens" for w in ("dozens",)},
    **{w: "unit:hundreds" for w in (
        "hundreds", "сотня", "сотни", "сотен")},
    **{w: "unit:thousands" for w in ("thousands", "тысяч")},
    **{w: "unit:fortnight" for w in ("fortnight", "fortnights")},
    **{w: "dir:quarter" for w in ("четвертей",)},
    **{w: "dir:half" for w in ("половин",)},
    **{w: "unit:lira" for w in ("lire",)},
    # Ninth-wave axes (2026-12-16): colours and materials (closed
    # attribute sets), RU nominative-singular kinship/roles (only
    # oblique/plural forms were labelled: мать/отец, брат/сестра,
    # сын/дочь, муж/жена, врач/учитель), ё-forms of quality poles
    # (тяжёлый/лёгкий, тёмный, мёртвый, живой), today/сегодня and
    # event/concept antonyms (war/peace, birth/death, wedding/
    # divorce, arrival/departure, вход/выход, question/answer,
    # problem/solution, cause/effect, theory/practice, past/
    # future, memory/forgetting, правда/ложь in tier-1) flipped
    # silently (64/108 probed pairs CONFIRMED in at least one
    # layer). Generic open-class nouns (dog/cat, book/film) stay
    # unlabelled: no finite dictionary closes them. Synced
    # between answer_verifier and verifier.
    **{w: "dir:red" for w in ("red", "красный", "красная", "красное")},
    **{w: "dir:blue" for w in ("blue", "синий", "синяя", "синее")},
    **{w: "dir:green" for w in (
        "green", "зелёный", "зеленый", "зелёная", "зеленая")},
    **{w: "dir:yellow" for w in (
        "yellow", "жёлтый", "желтый", "жёлтая", "желтая")},
    **{w: "dir:black" for w in (
        "black", "чёрный", "черный", "чёрная", "черная")},
    **{w: "dir:white" for w in ("white", "белый", "белая", "белое")},
    **{w: "dir:orange" for w in ("orange", "оранжевый", "оранжевая")},
    **{w: "dir:purple" for w in (
        "purple", "фиолетовый", "фиолетовая")},
    **{w: "dir:pink" for w in ("pink", "розовый", "розовая")},
    **{w: "dir:brown" for w in ("brown", "коричневый", "коричневая")},
    **{w: "dir:grey" for w in ("grey", "gray", "серый", "серая")},
    **{w: "dir:gold" for w in ("gold", "золото", "золота")},
    **{w: "dir:silver" for w in ("silver", "серебро", "серебра")},
    **{w: "dir:copper" for w in ("copper", "медь", "меди")},
    **{w: "dir:bronze" for w in ("bronze", "бронза", "бронзы")},
    **{w: "dir:wood" for w in ("wood", "древесина", "древесины")},
    **{w: "dir:iron" for w in ("iron", "железо", "железа")},
    **{w: "dir:glass" for w in ("glass", "стекло", "стекла")},
    **{w: "dir:plastic" for w in ("plastic", "пластик", "пластика")},
    **{w: "dir:mothers" for w in ("мать",)},
    **{w: "dir:fathers" for w in ("отец",)},
    **{w: "dir:brothers" for w in ("брат",)},
    **{w: "dir:sisters" for w in ("сестра",)},
    **{w: "dir:sons" for w in ("сын",)},
    **{w: "dir:daughters" for w in ("дочь",)},
    **{w: "dir:husbands" for w in ("муж",)},
    **{w: "dir:wives" for w in ("жена",)},
    **{w: "dir:doctors" for w in ("врач",)},
    **{w: "dir:teachers" for w in ("учитель",)},
    **{w: "dir:students" for w in ("ученик",)},
    **{w: "dir:patients" for w in ("пациент",)},
    **{w: "dir:adults" for w in ("adult", "adults", "взрослый",
                                 "взрослая", "взрослые", "взрослых",
                                 "взрослым")},
    **{w: "dir:children" for w in (
        "child", "children", "ребёнок", "ребенок", "дети", "детей",
        "детям")},
    **{w: "dir:alive" for w in ("живой", "живая", "живые")},
    **{w: "dir:dead" for w in ("мёртвый", "мёртвая", "мёртвые")},
    **{w: "dir:open" for w in ("открытый", "открытая", "открыто")},
    **{w: "dir:closed" for w in (
        "закрытый", "закрытая", "закрыто")},
    **{w: "dir:free_ru" for w in (
        "бесплатный", "бесплатная", "бесплатно")},
    **{w: "dir:paid" for w in ("платный", "платная", "платно")},
    **{w: "dir:bright" for w in ("светлый", "светлая", "светло")},
    **{w: "dir:dark" for w in ("тёмный", "тёмная", "тёмно")},
    **{w: "dir:heavy" for w in ("тяжёлый", "тяжёлая")},
    **{w: "dir:light" for w in ("лёгкий", "лёгкая")},
    **{w: "dir:correct" for w in (
        "correct", "правильный", "правильная", "правильно")},
    **{w: "dir:wrong" for w in (
        "wrong", "неправильный", "неправильная", "неправильно")},
    **{w: "dir:mandatory" for w in (
        "mandatory", "обязательный", "обязательная", "обязательно")},
    **{w: "dir:optional" for w in (
        "optional", "необязательный", "необязательная")},
    **{w: "dir:legal" for w in (
        "legal", "законный", "законная", "законно")},
    **{w: "dir:illegal" for w in (
        "illegal", "незаконный", "незаконная", "незаконно")},
    **{w: "dir:guilty" for w in ("guilty", "виновный", "виновная",
                                  "виновен", "виновна")},
    **{w: "dir:innocent" for w in (
        "innocent", "невиновный", "невиновная", "невиновен")},
    **{w: "dir:war" for w in ("war", "война", "войны", "войну")},
    **{w: "dir:peace" for w in ("peace", "мир", "мира")},
    **{w: "dir:birth" for w in ("birth", "рождение", "рождения")},
    **{w: "dir:death" for w in ("death", "смерть", "смерти")},
    **{w: "dir:wedding" for w in ("wedding", "свадьба", "свадьбы")},
    **{w: "dir:divorce" for w in ("divorce", "развод", "развода")},
    **{w: "dir:arrival" for w in (
        "arrival", "прибытие", "прибытия", "прилёт", "прилет")},
    **{w: "dir:departure" for w in (
        "departure", "отправление", "отправления", "вылет")},
    **{w: "dir:entrance" for w in ("entrance", "вход", "входа")},
    **{w: "dir:exit" for w in ("exit", "выход", "выхода")},
    **{w: "dir:question" for w in (
        "question", "questions", "вопрос", "вопроса", "вопросы")},
    # "answer/ответ" stays unlabelled: ubiquitous in honest
    # paraphrase ("450 ответов"); the question label alone makes
    # a question/answer flip abstain from either side.
    **{w: "dir:problem" for w in (
        "problem", "problems", "проблема", "проблемы")},
    **{w: "dir:solution" for w in (
        "solution", "solutions", "решение", "решения")},
    **{w: "dir:cause" for w in ("cause", "причина", "причины")},
    **{w: "dir:effect" for w in (
        "effect", "следствие", "следствия", "последствие")},
    **{w: "dir:theory" for w in ("theory", "теория", "теории")},
    **{w: "dir:practice" for w in (
        "practice", "практика", "практики")},
    **{w: "dir:past" for w in ("past", "прошлое", "прошлого")},
    **{w: "dir:future" for w in ("future", "будущее", "будущего")},
    # "memory/память" stays unlabelled: core-domain word in
    # nearly every evidence line (also slowed the many-claims
    # path); the forgetting label alone makes the flip abstain.
    **{w: "dir:forgetting" for w in (
        "forgetting", "забвение", "забвения")},
    # "today/сегодня" stays unlabelled: honest sentence starter
    # ("Сегодня в каноне 450 ответов"); tomorrow/yesterday labels
    # already make a today-flip abstain.
    **{w: "dir:truth_ru" for w in ("истина", "истины", "правда",
                                    "правды")},
    **{w: "dir:lie_ru" for w in ("ложь", "лжи")},
    **{w: "dir:circle" for w in ("circle", "круг", "круга")},
    **{w: "dir:square" for w in ("square", "квадрат", "квадрата")},
    **{w: "dir:sun" for w in ("sun", "солнце", "солнца")},
    **{w: "dir:moon" for w in ("moon", "луна", "луны")},
    # Tenth-wave axes (2026-12-16): closed geographic/astronomic/
    # language sets (continents, oceans, planets, languages,
    # intercardinal compass points), RU royal/gender roles and
    # everyday quality antonyms (good/bad, same/different,
    # honest/dishonest, polite/rude, thick/thin, useful/useless,
    # important/unimportant, natural/artificial, real/fake,
    # serious/funny, brave/cowardly, direct/indirect, inner/outer,
    # clockwise/counterclockwise, позитивный/негативный,
    # прямой/косвенный, хороший/плохой, одинаковый/разный,
    # присутствующий/отсутствующий, истинный/ложный in tier-1)
    # flipped silently: 56/122 probed pairs CONFIRMED in at least
    # one layer, most in all three. Cardinal north/south/east/west
    # and север/юг/восток/запад were already labelled; the
    # intercardinal compounds were not. Synced between
    # answer_verifier and verifier.
    **{w: "dir:northeast" for w in ("northeast", "north-east")},
    **{w: "dir:southwest" for w in ("southwest", "south-west")},
    **{w: "dir:northwest" for w in ("northwest", "north-west")},
    **{w: "dir:southeast" for w in ("southeast", "south-east")},
    **{w: "dir:europe" for w in ("europe", "европа", "европы", "европе")},
    **{w: "dir:asia" for w in ("asia", "азия", "азии")},
    **{w: "dir:africa" for w in ("africa", "африка", "африки")},
    **{w: "dir:america" for w in ("america", "америка", "америки")},
    **{w: "dir:australia" for w in (
        "australia", "австралия", "австралии")},
    **{w: "dir:antarctica" for w in (
        "antarctica", "антарктида", "антарктиды")},
    **{w: "dir:atlantic" for w in (
        "atlantic", "атлантический", "атлантического")},
    **{w: "dir:pacific" for w in ("pacific", "тихий", "тихого")},
    **{w: "dir:indian_ocean" for w in ("indian", "индийский")},
    **{w: "dir:arctic" for w in ("arctic", "арктический", "северный")},
    **{w: "dir:mars" for w in ("mars", "марс", "марса")},
    **{w: "dir:venus" for w in ("venus", "венера", "венеры")},
    **{w: "dir:jupiter" for w in ("jupiter", "юпитер", "юпитера")},
    **{w: "dir:saturn" for w in ("saturn", "сатурн", "сатурна")},
    **{w: "dir:mercury" for w in ("mercury", "меркурий", "меркурия")},
    **{w: "dir:neptune" for w in ("neptune", "нептун", "нептуна")},
    **{w: "dir:uranus" for w in ("uranus", "уран", "урана")},
    **{w: "dir:english_lang" for w in (
        "english", "английский", "английского")},
    **{w: "dir:german_lang" for w in (
        "german", "немецкий", "немецкого")},
    **{w: "dir:russian_lang" for w in (
        "russian", "русский", "русского")},
    **{w: "dir:french_lang" for w in (
        "french", "французский", "французского")},
    **{w: "dir:spanish_lang" for w in (
        "spanish", "испанский", "испанского")},
    **{w: "dir:italian_lang" for w in (
        "italian", "итальянский", "итальянского")},
    **{w: "dir:prince" for w in ("prince", "принц", "принца")},
    **{w: "dir:princess" for w in (
        "princess", "принцесса", "принцессы")},
    **{w: "dir:actor" for w in ("actor", "actors", "актёр", "актер")},
    **{w: "dir:actress" for w in (
        "actress", "actresses", "актриса", "актрисы")},
    **{w: "dir:boy_ru" for w in ("мальчик", "мальчика", "мальчики")},
    **{w: "dir:girl_ru" for w in ("девочка", "девочки", "девочек")},
    **{w: "dir:king_ru" for w in ("король", "короля", "короли")},
    **{w: "dir:queen_ru" for w in ("королева", "королевы", "королев")},
    **{w: "dir:inner" for w in ("inner",)},
    **{w: "dir:outer" for w in ("outer",)},
    **{w: "dir:positive_ru" for w in (
        "позитивный", "позитивная", "позитивно")},
    **{w: "dir:negative_ru" for w in (
        "негативный", "негативная", "негативно")},
    **{w: "dir:direct" for w in ("direct", "directly")},
    **{w: "dir:indirect" for w in ("indirect", "indirectly")},
    **{w: "dir:direct_ru" for w in (
        "прямой", "прямая", "прямое", "прямо")},
    **{w: "dir:indirect_ru" for w in (
        "косвенный", "косвенная", "косвенно")},
    **{w: "dir:honest" for w in (
        "honest", "honestly", "честный", "честная", "честно")},
    **{w: "dir:dishonest" for w in (
        "dishonest", "нечестный", "нечестная", "нечестно")},
    **{w: "dir:polite" for w in (
        "polite", "politely", "вежливый", "вежливая", "вежливо")},
    **{w: "dir:rude" for w in (
        "rude", "rudely", "грубый", "грубая", "грубо")},
    **{w: "dir:thick" for w in (
        "thick", "толстый", "толстая", "толстое")},
    **{w: "dir:thin" for w in ("thin", "тонкий", "тонкая", "тонкое")},
    **{w: "dir:good" for w in ("good",)},
    **{w: "dir:bad" for w in ("bad", "badly")},
    **{w: "dir:good_ru" for w in (
        "хороший", "хорошая", "хорошее", "хорошо")},
    **{w: "dir:bad_ru" for w in ("плохой", "плохая", "плохое", "плохо")},
    **{w: "dir:true_ru" for w in (
        "истинный", "истинная", "истинно")},
    **{w: "dir:false_ru" for w in ("ложный", "ложная", "ложно")},
    **{w: "dir:same" for w in ("same",)},
    **{w: "dir:different" for w in ("different", "differently")},
    **{w: "dir:same_ru" for w in (
        "одинаковый", "одинаковая", "одинаково")},
    **{w: "dir:different_ru" for w in ("разный", "разная", "разные")},
    **{w: "dir:present_ru" for w in (
        "присутствующий", "присутствующая", "присутствующие")},
    **{w: "dir:absent_ru" for w in (
        "отсутствующий", "отсутствующая", "отсутствующие")},
    **{w: "dir:useful" for w in (
        "useful", "полезный", "полезная", "полезно")},
    **{w: "dir:useless" for w in (
        "useless", "бесполезный", "бесполезная", "бесполезно")},
    **{w: "dir:important" for w in (
        "important", "важный", "важная", "важно")},
    **{w: "dir:unimportant" for w in (
        "unimportant", "неважный", "неважная", "неважно")},
    **{w: "dir:natural" for w in (
        "natural", "естественный", "естественная", "естественно")},
    **{w: "dir:artificial" for w in (
        "artificial", "искусственный", "искусственная",
        "искусственно")},
    **{w: "dir:real" for w in ("real", "настоящий", "настоящая")},
    **{w: "dir:fake" for w in ("fake", "фальшивый", "фальшивая")},
    **{w: "dir:clockwise" for w in ("clockwise",)},
    **{w: "dir:counterclockwise" for w in (
        "counterclockwise", "anticlockwise")},
    **{w: "dir:serious" for w in (
        "serious", "серьёзный", "серьезный", "серьёзная",
        "серьезная", "серьёзно", "серьезно")},
    **{w: "dir:funny" for w in (
        "funny", "смешной", "смешная", "смешно")},
    **{w: "dir:brave" for w in (
        "brave", "смелый", "смелая", "смело")},
    **{w: "dir:cowardly" for w in (
        "cowardly", "трусливый", "трусливая", "трусливо")},
    # Eleventh-wave axes (2026-12-16): verb base/infinitive forms
    # (past/participle poles existed, add/remove, include/exclude,
    # купить/продать, выиграть/проиграть, принять/отклонить,
    # отправить/получить, открыть/закрыть, начать/закончить,
    # увеличить/уменьшить did not), missing verb axes (teach/
    # learn, remember/forget, love/hate, agree/disagree, allow/
    # forbid, connect/disconnect, lock/unlock, upload/download,
    # push/pull, approve/deny), closed sets (earth/air, fire/
    # water, solid/liquid/gas, rook/bishop, knight/pawn, hearts/
    # spades, clubs/diamonds, мажор/минор) and quality poles
    # (urban/rural, ancient/modern, general/specific, smooth/
    # rough, deep/shallow, wide/narrow, ready/unready, necessary/
    # unnecessary, formal/informal, главный/второстепенный,
    # твёрдый/жидкий) flipped silently: 59/130 probed pairs
    # CONFIRMED in at least one layer, most in all three.
    # "like"/"show"/"земля"/"разрешает" stay unlabelled
    # (ubiquitous in honest rewording); dislike/hide/скрыть/
    # воздух/запрещает alone abstain those flips.
    # Synced between answer_verifier and verifier.
    **{w: "dir:approved" for w in (
        "approve", "approved", "approves", "approval",
        "одобрить", "одобрил", "одобрила", "одобрено")},
    **{w: "dir:denied" for w in (
        "deny", "denied", "denies", "denial")},
    **{w: "dir:added" for w in (
        "add", "adds", "adding", "добавить", "добавил",
        "добавила", "добавляет")},
    **{w: "dir:removed" for w in (
        "remove", "removes", "removal", "delete", "deleted",
        "deletes", "deletion", "удалить", "удалил", "удалила",
        "удаляет")},
    **{w: "dir:created" for w in (
        "create", "created", "creates", "creation",
        "создать", "создал", "создала", "создаёт", "создает")},
    **{w: "dir:teach" for w in (
        "teach", "taught", "teaches", "teaching",
        "учить", "учил", "учила", "учит")},
    **{w: "dir:learn" for w in (
        "learn", "learned", "learnt", "learns", "learning",
        "учиться", "учился", "училась", "выучить", "выучил")},
    **{w: "dir:remember" for w in (
        "remember", "remembered", "remembers",
        "помнить", "помнил", "помнила", "помнит")},
    **{w: "dir:forget" for w in (
        "forget", "forgot", "forgets", "forgotten",
        "забыть", "забыл", "забыла", "забывает")},
    **{w: "dir:love" for w in (
        "love", "loved", "loves", "любить", "любит", "любил",
        "любила")},
    **{w: "dir:hate" for w in (
        "hate", "hated", "hates", "ненавидеть", "ненавидит",
        "ненавидел", "ненавидела")},
    **{w: "dir:dislike" for w in ("dislike", "disliked", "dislikes")},
    **{w: "dir:agree" for w in (
        "agree", "agreed", "agrees", "agreement",
        "согласиться", "согласился", "согласилась", "согласен",
        "согласна", "согласны")},
    **{w: "dir:disagree" for w in (
        "disagree", "disagreed", "disagrees", "disagreement")},
    **{w: "dir:may" for w in (
        "allow", "allowed", "allows", "разрешить", "разрешил",
        "разрешила")},
    **{w: "dir:forbidden" for w in (
        "forbid", "forbidden", "forbids", "banned",
        "запретить", "запретил", "запретила", "запрещает",
        "запрещено", "запрещена", "запрещён", "запрещен")},
    **{w: "dir:included" for w in (
        "include", "including", "включить", "включил",
        "включила", "включает")},
    **{w: "dir:excluded" for w in (
        "exclude", "excluding", "исключить", "исключил",
        "исключила", "выключить", "выключил", "выключила",
        "выключает")},
    **{w: "dir:connected" for w in (
        "connect", "connected", "connects", "connection",
        "подключить", "подключил", "подключила", "подключено")},
    **{w: "dir:disconnected" for w in (
        "disconnect", "disconnected", "disconnects",
        "отключить", "отключил", "отключила", "отключено")},
    **{w: "dir:locked" for w in (
        "lock", "locked", "locks", "заблокировать",
        "заблокировал", "заблокировано")},
    **{w: "dir:unlocked" for w in (
        "unlock", "unlocked", "unlocks", "разблокировать",
        "разблокировал", "разблокировано")},
    **{w: "dir:upload" for w in (
        "upload", "uploaded", "uploads", "выгрузить",
        "выгрузил", "выгружено")},
    **{w: "dir:download" for w in (
        "download", "downloaded", "downloads", "скачать",
        "скачал", "скачала", "скачано")},
    **{w: "dir:push" for w in (
        "push", "pushed", "pushes", "толкать", "толкнул",
        "толкнула")},
    **{w: "dir:pull" for w in (
        "pull", "pulled", "pulls", "тянуть", "тянул", "тянула")},
    **{w: "dir:hidden" for w in (
        "hide", "hid", "hidden", "hiding", "скрыть", "скрыл",
        "скрыла", "скрытый", "скрытая", "скрыто")},
    **{w: "dir:buy" for w in ("купить", "покупать", "покупал")},
    **{w: "dir:sell" for w in ("продать", "продавать", "продавал")},
    **{w: "dir:won" for w in ("выиграть", "выигрывать", "победить")},
    **{w: "dir:lost" for w in ("проиграть", "проигрывать")},
    **{w: "dir:accepted" for w in (
        "принять", "принимать", "принял", "приняла")},
    **{w: "dir:rejected" for w in (
        "отклонить", "отклонять", "отклонил", "отклонила")},
    **{w: "dir:up" for w in ("увеличить", "увеличивать", "повысить")},
    **{w: "dir:down" for w in ("уменьшить", "уменьшать", "снизить")},
    **{w: "dir:sent" for w in (
        "отправить", "отправлять", "отправил", "отправила")},
    **{w: "dir:received" for w in (
        "получить", "получать", "получил", "получила")},
    **{w: "dir:open" for w in ("открыть", "открывать", "открывает")},
    **{w: "dir:closed" for w in (
        "закрыть", "закрывать", "закрывает")},
    **{w: "dir:started" for w in ("начать", "начинать", "начал")},
    **{w: "dir:finished" for w in (
        "закончить", "заканчивать", "закончил", "завершить")},
    **{w: "dir:ordinal3" for w in (
        "third", "третий", "третья", "третье", "третьего")},
    **{w: "dir:ordinal4" for w in (
        "fourth", "четвёртый", "четвертый", "четвёртая",
        "четвертая")},
    **{w: "dir:ordinal2" for w in (
        "второй", "вторая", "второе", "второго")},
    **{w: "dir:earth_elem" for w in (
        "earth",)},
    **{w: "dir:air_elem" for w in ("air", "воздух", "воздуха")},
    **{w: "dir:fire_elem" for w in ("огонь", "огня")},
    **{w: "dir:water_elem" for w in ("water", "вода", "воды")},
    **{w: "dir:solid" for w in (
        "solid", "твёрдый", "твёрдая")},
    **{w: "dir:liquid" for w in (
        "liquid", "жидкий", "жидкая", "жидкость")},
    **{w: "dir:gas" for w in ("gas", "газ", "газа")},
    **{w: "dir:rook" for w in ("rook", "ладья", "ладьи")},
    **{w: "dir:bishop" for w in ("bishop", "слон", "слона")},
    **{w: "dir:knight" for w in ("knight", "конь", "коня")},
    **{w: "dir:pawn" for w in ("pawn", "пешка", "пешки")},
    **{w: "dir:hearts" for w in ("hearts", "черви", "червей")},
    **{w: "dir:spades" for w in ("spades", "пики", "пик")},
    **{w: "dir:clubs" for w in ("clubs", "трефы", "треф")},
    **{w: "dir:diamonds" for w in ("diamonds", "бубны", "бубен")},
    **{w: "dir:major_ru" for w in ("мажор", "мажора", "мажорный")},
    **{w: "dir:minor_ru" for w in ("минор", "минора", "минорный")},
    **{w: "dir:urban" for w in (
        "urban", "городской", "городская", "городские")},
    **{w: "dir:rural" for w in (
        "rural", "сельский", "сельская", "сельские")},
    **{w: "dir:ancient" for w in (
        "ancient", "древний", "древняя", "древние")},
    **{w: "dir:modern" for w in (
        "modern", "современный", "современная", "современные")},
    **{w: "dir:general" for w in ("general", "общий", "общая")},
    **{w: "dir:specific" for w in (
        "specific", "конкретный", "конкретная")},
    **{w: "dir:main_ru" for w in (
        "главный", "главная", "главное", "главные")},
    **{w: "dir:secondary_ru" for w in (
        "второстепенный", "второстепенная", "второстепенное")},
    **{w: "dir:smooth" for w in (
        "smooth", "гладкий", "гладкая", "гладкое")},
    **{w: "dir:rough" for w in (
        "rough", "шершавый", "шершавая", "шероховатый")},
    **{w: "dir:deep" for w in (
        "deep", "глубокий", "глубокая", "глубокое")},
    **{w: "dir:shallow" for w in ("shallow",)},
    **{w: "dir:wide" for w in (
        "wide", "широкий", "широкая", "широкое")},
    **{w: "dir:narrow" for w in (
        "narrow", "узкий", "узкая", "узкое")},
    **{w: "dir:ready" for w in (
        "ready", "готовый", "готовая", "готов", "готова",
        "готовы")},
    **{w: "dir:unready" for w in (
        "unready", "неготовый", "неготовая", "неготов")},
    **{w: "dir:necessary" for w in (
        "necessary", "нужный", "нужная", "нужно", "нужен",
        "необходимый", "необходимая")},
    **{w: "dir:unnecessary" for w in (
        "unnecessary", "ненужный", "ненужная", "ненужно")},
    **{w: "dir:formal" for w in (
        "formal", "официальный", "официальная", "официально")},
    **{w: "dir:informal" for w in (
        "informal", "неофициальный", "неофициальная",
        "неофициально")},

    # Twelfth-wave axes (2026-12-16): German was wholly
    # unlabelled (groß/klein, schnell/langsam, offen/
    # geschlossen, montag/dienstag, norden/süden, kaufen/
    # verkaufen, erlaubt/verboten, könig/königin ...) and the
    # answer tokeniser alphabet [a-zа-яё] split umlaut words
    # (groß->gro, süden->s+den), so no German label could ever
    # match; math/geometry/grammar closed sets (sum/
    # difference, numerator/denominator, even/odd, parallel/
    # perpendicular, horizontal/vertical, finite/infinite,
    # singular/plural, masculine/feminine) and ordinals past
    # fourth (fifth/sixth, пятый/шестой, erster/zweiter)
    # flipped silently too: 95/136 probed pairs CONFIRMED in
    # at least one layer, most in all three. German poles
    # reuse the EN/RU labels (groß=dir:big), ß and ss
    # spellings both listed (tier-1 casefolds ß->ss).
    # Ubiquitous/polysemous partners stay unlabelled (alt=
    # EN alt, arm=EN arm, tag=EN tag, hell=EN hell, gut=EN
    # gut, по, простое=simple, единственное=only, stadt/dorf
    # open nouns); the marked partner alone abstains the
    # flip. Synced between answer_verifier and verifier.
    **{w: "dir:big" for w in (
        "groß", "gross", "große", "grosse", "großer",
        "grosser", "großen", "grossen")},
    **{w: "dir:small" for w in (
        "klein", "kleine", "kleiner", "kleinen")},
    **{w: "dir:fast" for w in ("schnell", "schnelle")},
    **{w: "dir:slow" for w in ("langsam", "langsame")},
    **{w: "dir:young" for w in ("jung", "junge")},
    **{w: "dir:new" for w in ("neu", "neue", "neuer", "neuen")},
    **{w: "dir:old" for w in ("alte", "alten", "altem")},
    **{w: "dir:open" for w in ("offen", "offene")},
    **{w: "dir:closed" for w in (
        "geschlossen", "geschlossene")},
    **{w: "dir:beginning" for w in ("anfang", "anfangs")},
    **{w: "dir:ending" for w in ("ende", "endes", "schluss")},
    **{w: "cal:monday" for w in ("montag", "montags")},
    **{w: "cal:tuesday" for w in ("dienstag", "dienstags")},
    **{w: "cal:wednesday" for w in (
        "mittwoch", "mittwochs")},
    **{w: "cal:thursday" for w in (
        "donnerstag", "donnerstags")},
    **{w: "cal:friday" for w in ("freitag", "freitags")},
    **{w: "cal:saturday" for w in (
        "samstag", "samstags", "sonnabend")},
    **{w: "cal:sunday" for w in ("sonntag", "sonntags")},
    **{w: "cal:january" for w in ("januar",)},
    **{w: "cal:february" for w in ("februar",)},
    **{w: "cal:march" for w in ("märz", "maerz")},
    **{w: "cal:may" for w in ("mai",)},
    **{w: "cal:june" for w in ("juni",)},
    **{w: "cal:july" for w in ("juli",)},
    **{w: "cal:october" for w in ("oktober",)},
    **{w: "cal:december" for w in ("dezember",)},
    **{w: "dir:north" for w in (
        "norden", "nord", "nördlich", "noerdlich")},
    **{w: "dir:south" for w in (
        "süden", "sueden", "süd", "sued", "südlich",
        "suedlich")},
    **{w: "dir:east" for w in ("osten", "ost", "östlich",
        "oestlich")},
    **{w: "dir:west" for w in ("westen", "westlich")},
    **{w: "dir:left" for w in ("links", "linke", "linker")},
    **{w: "dir:right" for w in (
        "rechts", "rechte", "rechter")},
    **{w: "dir:above" for w in ("oben", "наверху")},
    **{w: "dir:below" for w in ("unten", "внизу")},
    **{w: "dir:hot" for w in (
        "heiß", "heiss", "heiße", "heisse")},
    **{w: "dir:cold" for w in ("kalt", "kalte")},
    **{w: "dir:bad" for w in ("schlecht", "schlechte")},
    **{w: "dir:correct" for w in ("richtig", "richtige")},
    **{w: "dir:wrong" for w in ("falsch", "falsche")},
    **{w: "dir:true_de" for w in ("wahr", "wahre")},
    **{w: "dir:more" for w in ("mehr",)},
    **{w: "dir:less" for w in ("weniger",)},
    **{w: "dir:always" for w in ("immer",)},
    **{w: "neg" for w in ("nie", "niemals")},
    **{w: "quant:all" for w in ("alle",)},
    **{w: "dir:none_de" for w in (
        "keine", "kein", "keiner", "keinem", "keinen")},
    **{w: "dir:buy" for w in ("kaufen", "kauft", "kaufte")},
    **{w: "dir:sell" for w in (
        "verkaufen", "verkauft", "verkaufte")},
    **{w: "dir:won" for w in (
        "gewinnen", "gewinnt", "gewonnen", "gewann")},
    **{w: "dir:lost" for w in (
        "verlieren", "verliert", "verloren", "verlor")},
    **{w: "dir:may" for w in ("erlaubt", "erlauben")},
    **{w: "dir:forbidden" for w in (
        "verboten", "verbieten")},
    **{w: "unit:night" for w in ("nacht", "nachts")},
    **{w: "dir:summer" for w in ("sommer",)},
    **{w: "dir:men" for w in (
        "mann", "männer", "maenner")},
    **{w: "dir:women" for w in ("frau", "frauen")},
    **{w: "dir:kings" for w in (
        "könig", "koenig", "könige", "koenige")},
    **{w: "dir:queens" for w in (
        "königin", "koenigin", "königinnen")},
    **{w: "dir:high_de" for w in ("hoch", "hohe", "hoher")},
    **{w: "dir:low_de" for w in ("niedrig", "niedrige")},
    **{w: "dir:strong" for w in ("stark", "starke")},
    **{w: "dir:weak" for w in ("schwach", "schwache")},
    **{w: "dir:rich" for w in ("reich", "reiche")},
    **{w: "dir:healthy" for w in ("gesund", "gesunde")},
    **{w: "dir:sick" for w in ("krank", "kranke")},
    **{w: "dir:alive" for w in ("lebendig", "lebendige")},
    **{w: "dir:dead" for w in ("tot", "tote", "toten")},
    **{w: "dir:public" for w in (
        "öffentlich", "oeffentlich", "öffentliche")},
    **{w: "dir:private" for w in ("privat",)},
    **{w: "dir:possible" for w in (
        "möglich", "moeglich", "mögliche")},
    **{w: "dir:impossible" for w in (
        "unmöglich", "unmoeglich", "unmögliche")},
    **{w: "dir:safe" for w in ("sicher", "sichere")},
    **{w: "dir:dangerous" for w in (
        "gefährlich", "gefaehrlich", "gefährliche")},
    **{w: "dir:cheap" for w in ("billig", "billige")},
    **{w: "dir:expensive" for w in ("teuer", "teure")},
    **{w: "dir:loud" for w in ("laut", "laute")},
    **{w: "dir:quiet" for w in ("leise",)},
    **{w: "dir:dark" for w in ("dunkel", "dunkle")},
    **{w: "dir:dry" for w in ("trocken", "trockene")},
    **{w: "dir:wet" for w in ("nass", "nasse")},
    **{w: "dir:full" for w in ("voll", "volle")},
    **{w: "dir:empty" for w in ("leer", "leere")},
    **{w: "dir:ready" for w in ("fertig", "fertige")},
    **{w: "dir:unready" for w in ("unfertig",)},
    **{w: "dir:important" for w in ("wichtig", "wichtige")},
    **{w: "dir:unimportant" for w in ("unwichtig",)},
    **{w: "dir:first" for w in (
        "erster", "erste", "erstes", "ersten")},
    **{w: "dir:ordinal2" for w in (
        "zweiter", "zweite", "zweites", "zweiten")},
    **{w: "dir:ordinal3" for w in (
        "dritter", "dritte", "drittes", "dritten")},
    **{w: "dir:ordinal4" for w in (
        "vierter", "vierte", "viertes", "vierten")},
    **{w: "dir:ordinal5" for w in (
        "fifth", "пятый", "пятая", "пятое",
        "fünfter", "fuenfter", "fünfte")},
    **{w: "dir:ordinal6" for w in (
        "sixth", "шестой", "шестая", "шестое",
        "sechster", "sechste")},
    **{w: "dir:ordinal7" for w in (
        "seventh", "седьмой", "седьмая", "седьмое",
        "siebter", "siebte")},
    **{w: "dir:ordinal8" for w in (
        "eighth", "восьмой", "восьмая", "восьмое",
        "achter", "achte")},
    **{w: "dir:ordinal9" for w in (
        "ninth", "девятый", "девятая", "девятое",
        "neunter", "neunte")},
    **{w: "dir:ordinal10" for w in (
        "tenth", "десятый", "десятая", "десятое",
        "zehnter", "zehnte")},
    **{w: "dir:inside" for w in ("indoor", "indoors")},
    **{w: "dir:outside" for w in ("outdoor", "outdoors")},
    **{w: "dir:upstairs" for w in ("upstairs",)},
    **{w: "dir:downstairs" for w in ("downstairs",)},
    **{w: "dir:foreground" for w in ("foreground",)},
    **{w: "dir:background" for w in ("background",)},
    **{w: "dir:front" for w in (
        "передний", "передняя", "переднее")},
    **{w: "dir:back" for w in (
        "задний", "задняя", "заднее")},
    **{w: "dir:against" for w in ("против",)},
    **{w: "dir:average" for w in ("average", "среднее", "среднем")},
    **{w: "dir:median" for w in (
        "median", "медиана", "медианы")},
    **{w: "dir:sum" for w in ("sum", "сумма", "суммы")},
    **{w: "dir:difference" for w in (
        "difference", "разность", "разности")},
    **{w: "dir:product" for w in (
        "product", "произведение", "произведения")},
    **{w: "dir:quotient" for w in (
        "quotient", "частное", "частного")},
    **{w: "dir:numerator" for w in (
        "numerator", "числитель", "числителя")},
    **{w: "dir:denominator" for w in (
        "denominator", "знаменатель", "знаменателя")},
    **{w: "dir:even" for w in (
        "even", "чётный", "чётная", "четный", "четная")},
    **{w: "dir:odd" for w in (
        "odd", "нечётный", "нечётная", "нечетный",
        "нечетная")},
    **{w: "dir:prime" for w in ("prime",)},
    **{w: "dir:composite" for w in (
        "composite", "составное", "составная")},
    **{w: "dir:acute" for w in (
        "acute", "острый", "острая", "острое")},
    **{w: "dir:obtuse" for w in (
        "obtuse", "тупой", "тупая", "тупое")},
    **{w: "dir:parallel" for w in (
        "parallel", "параллельный", "параллельная")},
    **{w: "dir:perpendicular" for w in (
        "perpendicular", "перпендикулярный",
        "перпендикулярная")},
    **{w: "dir:horizontal" for w in (
        "horizontal", "горизонтальный",
        "горизонтальная")},
    **{w: "dir:vertical" for w in (
        "vertical", "вертикальный", "вертикальная")},
    **{w: "dir:convex" for w in (
        "convex", "выпуклый", "выпуклая")},
    **{w: "dir:concave" for w in (
        "concave", "вогнутый", "вогнутая")},
    **{w: "dir:finite" for w in ("finite",)},
    **{w: "dir:infinite" for w in (
        "infinite", "бесконечный", "бесконечная")},
    **{w: "dir:discrete" for w in (
        "discrete", "дискретный", "дискретная")},
    **{w: "dir:continuous" for w in (
        "continuous", "непрерывный", "непрерывная")},
    **{w: "dir:random" for w in (
        "random", "случайный", "случайная")},
    **{w: "dir:deterministic" for w in (
        "deterministic", "детерминированный",
        "детерминированная")},
    **{w: "dir:synchronous" for w in (
        "synchronous", "синхронный", "синхронная")},
    **{w: "dir:asynchronous" for w in (
        "asynchronous", "асинхронный", "асинхронная")},
    **{w: "dir:frontend" for w in ("frontend",)},
    **{w: "dir:backend" for w in ("backend",)},
    **{w: "dir:senders" for w in (
        "отправитель", "отправителя")},
    **{w: "dir:receivers" for w in (
        "receiver", "получатель", "получателя")},
    **{w: "dir:authors" for w in ("автор", "автора")},
    **{w: "dir:readers" for w in ("читатель", "читателя")},
    **{w: "dir:subject" for w in (
        "subject", "субъект", "субъекта")},
    **{w: "dir:object" for w in (
        "object", "объект", "объекта")},
    **{w: "dir:active" for w in (
        "активный", "активная")},
    **{w: "dir:passive" for w in (
        "passive", "пассивный", "пассивная")},
    **{w: "dir:literal" for w in (
        "literal", "буквальный", "буквальная")},
    **{w: "dir:figurative" for w in (
        "figurative", "переносный", "переносная")},
    **{w: "dir:singular" for w in ("singular",)},
    **{w: "dir:plural" for w in (
        "plural", "множественное", "множественная")},
    **{w: "dir:masculine" for w in ("masculine",)},
    **{w: "dir:feminine" for w in ("feminine",)},

    **{w: "dir:client" for w in ("client", "клиент", "клиента")},
    **{w: "dir:server" for w in ("server", "сервер", "сервера")},
    **{w: "dir:input" for w in ("input", "ввод", "ввода")},
    **{w: "dir:output" for w in ("output", "вывод", "вывода")},
    # Thirteenth-wave axes (2026-12-16): taste, weather,
    # emotion/state, shapes, chemical elements, meals and
    # German season/daypart/taste/emotion/weather/shape
    # poles flipped silently: 94/176 probed flips CONFIRMED
    # in all three layers (sweet/sour, sunny/rainy,
    # angry/calm, triangle/rectangle, hydrogen/oxygen,
    # breakfast/dinner, süß/sauer, glücklich/traurig).
    # Ubiquitous clear stays unlabelled (cloudy alone
    # abstains); open instrument/genre nouns stay
    # unlabelled by design. Synced between
    # answer_verifier and verifier; derivation shares the
    # answer vocabulary.
    **{w: "taste:sweet" for w in (
        "sweet", "сладкий", "сладкая", "сладкое", "сладкие",
        "süß", "süss", "suess", "süße", "süsse")},
    **{w: "taste:sour" for w in (
        "sour", "кислый", "кислая", "кислое", "кислые",
        "sauer", "saure")},
    **{w: "taste:bitter" for w in (
        "bitter", "горький", "горькая", "горькое",
        "горькие")},
    **{w: "taste:salty" for w in (
        "salty", "солёный", "солёная", "солёное",
        "соленый", "соленая", "соленое")},
    **{w: "taste:spicy" for w in ("spicy",)},
    **{w: "taste:mild" for w in ("mild", "milde")},
    # Re-asserted after the taste row (2026-12-17): taste:mild
    # silently overrode scope:severity, so "works in mild
    # cases" confirmed the widened bare claim while severe/
    # moderate abstained. The spicy/mild flip still mismatches
    # (taste:spicy vs scope:severity).
    **{w: "scope:severity" for w in ("mild",)},
    # Re-asserted after the German dir:big row (2026-12-17):
    # EN finance "returned 10 percent gross after March"
    # confirmed the widened bare claim; gross/klein flip still
    # mismatches (scope:finance_basis vs dir:small).
    **{w: "scope:finance_basis" for w in ("gross",)},
    **{w: "weather:sunny" for w in (
        "sunny", "солнечный", "солнечная", "солнечное",
        "sonnig", "sonnige")},
    **{w: "weather:rainy" for w in (
        "rainy", "дождливый", "дождливая", "дождливое",
        "regnerisch", "regnerische")},
    **{w: "weather:cloudy" for w in (
        "cloudy", "облачный", "облачная", "облачное",
        "bewölkt", "bewoelkt")},
    **{w: "weather:windy" for w in (
        "windy", "ветреный", "ветреная", "ветреное",
        "windig", "windige")},
    **{w: "weather:snowy" for w in (
        "snowy", "снежный", "снежная", "снежное")},
    **{w: "dir:angry" for w in (
        "angry", "сердитый", "сердитая", "сердитое",
        "wütend", "wuetend")},
    **{w: "dir:calm" for w in (
        "calm", "спокойный", "спокойная", "спокойное",
        "ruhig", "ruhige")},
    **{w: "dir:afraid" for w in ("afraid", "fearful")},
    **{w: "dir:confident" for w in ("confident",)},
    **{w: "dir:tired" for w in (
        "tired", "усталый", "усталая", "усталое",
        "müde", "muede")},
    **{w: "dir:energetic" for w in (
        "energetic", "бодрый", "бодрая", "бодрое")},
    **{w: "dir:cheerful" for w in (
        "cheerful", "весёлый", "весёлая", "весёлое",
        "веселый", "веселая", "веселое",
        "glücklich", "gluecklich", "glückliche")},
    **{w: "dir:sad" for w in (
        "печальный", "печальная", "печальное",
        "traurig", "traurige")},
    **{w: "shape:triangle" for w in (
        "triangle", "треугольник", "треугольника",
        "dreieck")},
    **{w: "shape:rectangle" for w in (
        "rectangle", "прямоугольник", "прямоугольника",
        "rechteck")},
    **{w: "shape:round" for w in (
        "круглый", "круглая", "круглое", "круглые")},
    **{w: "shape:square_adj" for w in (
        "квадратный", "квадратная", "квадратное",
        "квадратные")},
    **{w: "shape:circle_de" for w in ("kreis",)},
    **{w: "shape:square_de" for w in ("quadrat",)},
    **{w: "elem:hydrogen" for w in (
        "hydrogen", "водород", "водорода")},
    **{w: "elem:oxygen" for w in (
        "oxygen", "кислород", "кислорода")},
    **{w: "elem:carbon" for w in (
        "carbon", "углерод", "углерода")},
    **{w: "elem:nitrogen" for w in (
        "nitrogen", "азот", "азота")},
    **{w: "dir:spring_de" for w in ("frühling", "fruehling")},
    **{w: "dir:autumn_de" for w in ("herbst",)},
    **{w: "dir:morning_de" for w in ("morgen", "morgens")},
    **{w: "dir:evening_de" for w in ("abend", "abends")},
    **{w: "meal:breakfast" for w in (
        "breakfast", "завтрак", "завтрака", "frühstück",
        "fruehstueck")},
    **{w: "meal:lunch" for w in (
        "lunch", "обед", "обеда", "mittagessen")},
    **{w: "meal:dinner" for w in (
        "dinner", "ужин", "ужина", "abendessen")},
    **{w: "dir:hungry" for w in (
        "hungry", "голодный", "голодная", "голодное",
        "hungrig")},
    **{w: "dir:thirsty" for w in ("thirsty", "durstig")},
    **{w: "dir:married" for w in (
        "женатый", "женатая", "женатые")},
    **{w: "dir:single" for w in (
        "холостой", "холостая", "холостые")},
    # Fourteenth-wave axes (2026-12-16): base adjectives,
    # kinship extensions and German poles flipped silently:
    # 144/426 probed flips CONFIRMED in at least one layer
    # (raw/cooked, fresh/stale, ripe/unripe, sharp/blunt,
    # warm/cool, tall/long vs short, high/low, grandfather/
    # grandmother, uncle/aunt, heads/tails, certain/
    # uncertain, lawful/unlawful, noisy/silent, сырой/
    # варёный, высокий/низкий, дедушка/бабушка, wach/
    # schlafend, sichtbar/unsichtbar, mutter/vater, lang/
    # kurz, oft/selten, innen/außen). next/previous were
    # contrastive-only in the answer layer; tier-1 confirmed
    # the flip, so both dictionaries now label them.
    # Ubiquitous well/able/master/alt and deictics here/
    # there, up/down, near/far (hier/dort, nah/fern) stay
    # unlabelled; the labelled partner abstains the flip.
    # Synced between answer_verifier and verifier;
    # derivation shares the answer vocabulary.
    **{w: "dir:ill" for w in ("ill",)},
    **{w: "dir:raw" for w in (
        "raw", "сырой", "сырая", "сырое", "сырые",
        "roh", "rohe")},
    **{w: "dir:cooked" for w in (
        "cooked", "варёный", "варёная", "варёное",
        "вареный", "вареная", "gekocht", "gekochte")},
    **{w: "dir:fresh" for w in (
        "fresh", "свежий", "свежая", "свежее", "свежие",
        "frisch", "frische")},
    **{w: "dir:stale" for w in (
        "stale", "несвежий", "несвежая", "несвежее")},
    **{w: "dir:ripe" for w in (
        "ripe", "спелый", "спелая", "спелое", "спелые",
        "reif", "reife")},
    **{w: "dir:unripe" for w in (
        "unripe", "неспелый", "неспелая", "неспелое",
        "unreif", "unreife")},
    **{w: "dir:sharp" for w in (
        "sharp", "острый", "острая", "острое", "острые",
        "scharf", "scharfe")},
    **{w: "dir:blunt" for w in (
        "blunt", "тупой", "тупая", "тупое",
        "stumpf", "stumpfe")},
    **{w: "dir:warm" for w in (
        "warm", "warme", "тёплый", "тёплая", "тёплое",
        "теплый", "теплая", "теплое")},
    **{w: "dir:cool" for w in (
        "cool", "прохладный", "прохладная", "прохладное",
        "kühl", "kuehl", "kühle")},
    **{w: "dir:tall" for w in (
        "tall", "высокий", "высокая", "высокое", "высокие")},
    **{w: "dir:long" for w in (
        "long", "длинный", "длинная", "длинное", "длинные",
        "lang", "lange")},
    **{w: "dir:short" for w in (
        "short", "короткий", "короткая", "короткое",
        "короткие", "kurz", "kurze")},
    **{w: "dir:high" for w in ("high",)},
    **{w: "dir:low" for w in (
        "low", "низкий", "низкая", "низкое", "низкие")},
    **{w: "dir:next" for w in (
        "next", "следующий", "следующая", "следующее",
        "следующие", "nächster", "nächste", "nächstes",
        "naechster", "naechste")},
    **{w: "dir:previous" for w in (
        "previous", "предыдущий", "предыдущая",
        "предыдущее", "предыдущие", "vorheriger",
        "vorherige", "vorheriges")},
    **{w: "dir:grandfather" for w in (
        "grandfather", "дедушка", "дедушки",
        "großvater", "grossvater")},
    **{w: "dir:grandmother" for w in (
        "grandmother", "бабушка", "бабушки",
        "großmutter", "grossmutter")},
    **{w: "dir:uncle" for w in (
        "uncle", "дядя", "дяди", "onkel")},
    **{w: "dir:aunt" for w in (
        "aunt", "тётя", "тёти", "тетя", "тети", "tante")},
    **{w: "dir:nephew" for w in ("nephew",)},
    **{w: "dir:niece" for w in ("niece",)},
    **{w: "dir:hero" for w in ("hero",)},
    **{w: "dir:heroine" for w in ("heroine",)},
    **{w: "dir:waiter" for w in ("waiter",)},
    **{w: "dir:waitress" for w in ("waitress",)},
    **{w: "coin:heads" for w in ("heads",)},
    **{w: "coin:tails" for w in ("tails",)},
    **{w: "dir:bachelor" for w in ("bachelor",)},
    **{w: "dir:certain" for w in ("certain",)},
    **{w: "dir:uncertain" for w in ("uncertain",)},
    **{w: "dir:unable" for w in ("unable",)},
    **{w: "dir:lawful" for w in ("lawful",)},
    **{w: "dir:unlawful" for w in ("unlawful",)},
    **{w: "dir:harmless" for w in ("harmless",)},
    **{w: "dir:harmful" for w in ("harmful",)},
    **{w: "dir:noisy" for w in ("noisy",)},
    **{w: "dir:silent" for w in ("silent",)},
    **{w: "dir:available" for w in (
        "доступный", "доступная", "доступное", "доступные")},
    **{w: "dir:unavailable" for w in (
        "недоступный", "недоступная", "недоступное",
        "недоступные")},
    **{w: "dir:early" for w in (
        "ранний", "ранняя", "раннее", "ранние", "früh",
        "frueh")},
    **{w: "dir:late" for w in (
        "поздний", "поздняя", "позднее", "поздние",
        "spät", "spaet")},
    **{w: "dir:awake" for w in (
        "wach", "бодрствующий", "бодрствующая")},
    **{w: "dir:asleep" for w in (
        "schlafend", "спящий", "спящая")},
    **{w: "dir:present" for w in ("anwesend",)},
    **{w: "dir:absent" for w in ("abwesend",)},
    **{w: "dir:visible" for w in ("sichtbar",)},
    **{w: "dir:hidden" for w in ("unsichtbar",)},
    **{w: "dir:known" for w in ("bekannt", "bekannte")},
    **{w: "dir:unknown" for w in (
        "unbekannt", "unbekannte")},
    **{w: "dir:guilty" for w in ("schuldig",)},
    **{w: "dir:innocent" for w in ("unschuldig",)},
    **{w: "dir:temporary" for w in ("vorübergehend",)},
    **{w: "dir:permanent" for w in ("dauerhaft",)},
    **{w: "dir:clean" for w in ("sauber", "saubere")},
    **{w: "dir:dirty" for w in (
        "schmutzig", "schmutzige")},
    **{w: "dir:free" for w in ("frei", "freie")},
    **{w: "dir:occupied" for w in ("beschäftigt",)},
    **{w: "dir:soft" for w in ("weich", "weiche")},
    **{w: "dir:hard" for w in ("hart", "harte")},
    **{w: "dir:wide" for w in ("breit", "breite")},
    **{w: "dir:narrow" for w in ("schmal", "schmale")},
    **{w: "dir:heavy_de" for w in ("schwer", "schwere")},
    **{w: "dir:light_de" for w in ("leicht", "leichte")},
    **{w: "dir:easy_de" for w in ("einfach", "einfache")},
    **{w: "dir:difficult_de" for w in (
        "schwierig", "schwierige")},
    **{w: "dir:best" for w in ("bester", "beste")},
    **{w: "dir:worst" for w in (
        "schlechtester", "schlechteste")},
    **{w: "dir:often" for w in ("oft",)},
    **{w: "dir:rarely" for w in ("selten",)},
    **{w: "dir:inside" for w in ("innen",)},
    **{w: "dir:outside" for w in ("außen", "aussen")},
    **{w: "dir:mothers" for w in ("mutter",)},
    **{w: "dir:fathers" for w in ("vater",)},
    **{w: "dir:sons" for w in ("sohn",)},
    **{w: "dir:daughters" for w in ("tochter",)},
    **{w: "dir:brothers" for w in ("bruder",)},
    **{w: "dir:sisters" for w in ("schwester",)},
    **{w: "dir:husbands" for w in ("ehemann",)},
    **{w: "dir:wives" for w in ("ehefrau",)},
    **{w: "dir:deep" for w in ("tief", "tiefe")},
    **{w: "dir:shallow" for w in ("flach", "flache")},
    **{w: "dir:thick" for w in ("dick", "dicke")},
    **{w: "dir:thin" for w in ("dünn", "duenn", "dünne")},
    # Fifteenth-wave axes (2026-12-16): role/status/mode
    # poles flipped silently: 76/228 probed flips CONFIRMED
    # in at least one layer (manual/automatic, analog/
    # digital, wired/wireless, official/unofficial,
    # primary/secondary, tame/wild, human/animal/plant,
    # winner/loser, victim/attacker, guest/host, ручной/
    # автоматический, домашний/дикий, покупатель/продавец,
    # победитель/проигравший, гость/хозяин, работодатель/
    # работник, verheiratet/ledig, manuell/automatisch,
    # freiwillig/pflichtig, männlich/weiblich, lehrer/
    # schüler, käufer/verkäufer, gast/gastgeber, gewinner/
    # verlierer, dawn/dusk, sunrise/sunset, рассвет/закат,
    # sonnenaufgang/sonnenuntergang, приезд/отъезд,
    # eingang/ausgang, ankunft/abfahrt, geburt/tod, frage/
    # antwort, ursache/wirkung). Synced between
    # answer_verifier and verifier; derivation shares the
    # answer vocabulary.
    **{w: "dir:manual" for w in (
        "manual", "ручной", "ручная", "ручное", "ручные",
        "manuell", "manuelle")},
    **{w: "dir:automatic" for w in (
        "automatic", "автоматический", "автоматическая",
        "автоматическое", "автоматические", "automatisch",
        "automatische")},
    **{w: "dir:analog" for w in (
        "analog", "аналоговый", "аналоговая", "аналоговое")},
    **{w: "dir:digital" for w in (
        "digital", "цифровой", "цифровая", "цифровое",
        "цифровые")},
    **{w: "dir:wired" for w in ("wired",)},
    **{w: "dir:wireless" for w in ("wireless",)},
    **{w: "dir:official" for w in ("official",)},
    **{w: "dir:unofficial" for w in ("unofficial",)},
    **{w: "dir:primary" for w in ("primary",)},
    **{w: "dir:secondary" for w in ("secondary",)},
    **{w: "dir:tame" for w in (
        "tame", "домашний", "домашняя", "домашнее",
        "домашние")},
    **{w: "dir:wild" for w in (
        "wild", "дикий", "дикая", "дикое", "дикие")},
    **{w: "dir:human" for w in ("human", "humans")},
    **{w: "dir:animal" for w in ("animal", "animals")},
    **{w: "dir:plant" for w in ("plant", "plants")},
    **{w: "dir:winner" for w in (
        "winner", "winners", "победитель", "победителя",
        "победители", "gewinner")},
    **{w: "dir:loser" for w in (
        "loser", "losers", "проигравший", "проигравшая",
        "проигравшие", "verlierer")},
    **{w: "dir:victim" for w in ("victim", "victims")},
    **{w: "dir:attacker" for w in ("attacker", "attackers")},
    **{w: "dir:guest" for w in (
        "guest", "guests", "гость", "гостя", "гости",
        "gast")},
    **{w: "dir:host" for w in (
        "host", "hosts", "хозяин", "хозяина", "хозяева",
        "gastgeber")},
    **{w: "dir:buyer" for w in (
        "покупатель", "покупателя", "покупатели",
        "käufer", "kaeufer")},
    **{w: "dir:seller" for w in (
        "продавец", "продавца", "продавцы", "verkäufer",
        "verkaeufer")},
    **{w: "dir:employer" for w in (
        "работодатель", "работодателя", "работодатели")},
    **{w: "dir:employee" for w in (
        "работник", "работника", "работники")},
    **{w: "dir:married" for w in (
        "женатый", "женатая", "женатые", "verheiratet",
        "verheiratete")},
    **{w: "dir:single" for w in (
        "холостой", "холостая", "холостые", "ledig",
        "ledige")},
    **{w: "dir:voluntary" for w in (
        "freiwillig", "freiwillige")},
    **{w: "dir:mandatory" for w in ("pflichtig",)},
    **{w: "dir:male" for w in (
        "männlich", "maennlich", "männliche")},
    **{w: "dir:female" for w in ("weiblich", "weibliche")},
    **{w: "dir:teacher" for w in ("lehrer",)},
    **{w: "dir:student" for w in ("schüler", "schueler")},
    **{w: "dir:dawn" for w in (
        "dawn", "рассвет", "рассвета", "восход",
        "восхода", "sonnenaufgang")},
    **{w: "dir:dusk" for w in (
        "dusk", "закат", "заката", "sonnenuntergang")},
    **{w: "dir:sunrise" for w in ("sunrise",)},
    **{w: "dir:sunset" for w in ("sunset",)},
    **{w: "dir:arrival" for w in (
        "приезд", "приезда", "ankunft")},
    **{w: "dir:departure" for w in (
        "отъезд", "отъезда", "abfahrt")},
    **{w: "dir:entrance" for w in ("eingang",)},
    **{w: "dir:exit" for w in ("ausgang",)},
    **{w: "dir:birth" for w in ("geburt",)},
    **{w: "dir:death" for w in ("tod",)},
    **{w: "dir:question" for w in ("frage",)},
    **{w: "dir:cause" for w in ("ursache",)},
    **{w: "dir:effect" for w in ("wirkung",)},
    # Sixteenth-wave axes (2026-12-16): stability/friend/
    # success poles flipped silently: 176/214 probed flips
    # CONFIRMED in at least one layer (stable/unstable,
    # regular/irregular, superior/inferior, top/bottom,
    # forward/backward, national/international, debit/
    # credit, asset/liability, customer/vendor, emperor/
    # empress, heaven/hell, angel/demon, attack/defense,
    # friend/enemy, joy/sorrow, happiness/sadness,
    # pleasure/pain, hope/despair, success/failure, fact/
    # opinion, reality/fantasy, weekday/weekend, island/
    # mainland, busy/idle, frozen/melted, accurate/
    # inaccurate, similar/dissimilar, equal/unequal,
    # together/alone, immigration/emigration, revenue/
    # cost and RU/DE equivalents). Synced between
    # answer_verifier and verifier; derivation shares the
    # answer vocabulary. Ubiquitous poles stay unlabelled
    # (fact, hope, revenue, credit/кредит, normal,
    # ordinary, similar/похожий/ähnlich, точный/genau,
    # gleich, busy, together/вместе, обычный, один,
    # life/leben/жизнь); the labelled partner abstains
    # the flip both ways.
    **{w: "dir:stable" for w in (
        "stable", "стабильный", "стабильная", "стабильные",
        "stabil", "stabile")},
    **{w: "dir:unstable" for w in (
        "unstable", "нестабильный", "нестабильная",
        "нестабильные", "instabil", "instabile")},
    **{w: "dir:irregular" for w in (
        "irregular", "unregelmäßig", "unregelmässig",
        "unregelmäßige")},
    **{w: "dir:abnormal" for w in ("abnormal",)},
    **{w: "dir:unusual" for w in (
        "extraordinary", "необычный", "необычная",
        "необычные")},
    **{w: "dir:superior" for w in ("superior",)},
    **{w: "dir:inferior" for w in ("inferior",)},
    **{w: "dir:above" for w in ("top", "верх", "верха")},
    **{w: "dir:below" for w in ("bottom", "низ", "низа")},
    **{w: "dir:forward" for w in (
        "forward", "forwards", "вперёд", "вперед",
        "vorwärts", "vorwaerts")},
    **{w: "dir:backward" for w in (
        "backward", "backwards", "назад", "rückwärts",
        "rueckwaerts")},
    **{w: "dir:local" for w in ("lokal", "lokale")},
    **{w: "dir:global" for w in (
        "global", "глобальный", "глобальная",
        "глобальные", "globale")},
    **{w: "dir:national" for w in (
        "national", "национальный", "национальная",
        "национальные", "nationale")},
    **{w: "dir:international" for w in (
        "international", "международный",
        "международная", "международные",
        "internationale")},
    **{w: "dir:debit" for w in ("debit", "дебет", "дебета")},
    **{w: "dir:asset" for w in (
        "asset", "assets", "актив", "актива", "активы")},
    **{w: "dir:liability" for w in (
        "liability", "liabilities", "пассив", "пассива",
        "пассивы")},
    **{w: "dir:withdrawal" for w in (
        "withdrawal", "withdrawals", "withdrawn")},
    **{w: "dir:buyer" for w in (
        "customer", "customers", "клиент", "клиента",
        "клиенты", "kunde", "kunden")},
    **{w: "dir:seller" for w in ("vendor", "vendors")},
    **{w: "dir:emperor" for w in (
        "emperor", "emperors", "император", "императора",
        "императоры", "kaiser")},
    **{w: "dir:empress" for w in (
        "empress", "императрица", "императрицы",
        "kaiserin")},
    **{w: "dir:heaven" for w in (
        "heaven", "рай", "рая", "himmel")},
    **{w: "dir:hell" for w in (
        "hell", "ад", "ада", "hölle", "hoelle")},
    **{w: "dir:angel" for w in (
        "angel", "angels", "ангел", "ангела", "ангелы",
        "engel")},
    **{w: "dir:demon" for w in (
        "demon", "demons", "демон", "демона", "демоны",
        "dämon", "daemon")},
    **{w: "dir:attack" for w in (
        "attack", "attacks", "атака", "атаки", "angriff")},
    **{w: "dir:defense" for w in (
        "defense", "defence", "оборона", "обороны",
        "verteidigung")},
    **{w: "dir:friend" for w in (
        "friend", "friends", "друг", "друга", "друзья",
        "freund", "freunde")},
    **{w: "dir:enemy" for w in (
        "enemy", "enemies", "враг", "врага", "враги",
        "feind", "feinde")},
    **{w: "dir:joy" for w in (
        "joy", "радость", "радости", "freude")},
    **{w: "dir:sorrow" for w in (
        "sorrow", "печаль", "печали", "trauer")},
    **{w: "dir:happiness" for w in (
        "happiness", "счастье", "счастья", "glück",
        "glueck")},
    **{w: "dir:sadness" for w in (
        "sadness", "несчастье", "несчастья", "unglück",
        "unglueck")},
    **{w: "dir:pleasure" for w in (
        "pleasure", "удовольствие", "удовольствия",
        "vergnügen", "vergnuegen")},
    **{w: "dir:pain" for w in (
        "pain", "боль", "боли", "schmerz")},
    **{w: "dir:despair" for w in (
        "despair", "отчаяние", "отчаяния",
        "verzweiflung")},
    **{w: "dir:success" for w in (
        "success", "успех", "успеха", "успехи", "erfolg")},
    **{w: "dir:failure" for w in (
        "failure", "failures", "неудача", "неудачи",
        "misserfolg")},
    **{w: "dir:opinion" for w in (
        "opinion", "opinions", "мнение", "мнения",
        "meinung")},
    **{w: "dir:reality" for w in (
        "reality", "реальность", "реальности",
        "wirklichkeit")},
    **{w: "dir:fantasy" for w in (
        "fantasy", "фантазия", "фантазии", "fantasie")},
    **{w: "dir:weekday" for w in (
        "weekday", "weekdays", "будний", "будние",
        "werktag")},
    **{w: "dir:weekend" for w in (
        "weekend", "weekends", "выходной", "выходные",
        "wochenende")},
    **{w: "dir:island" for w in (
        "island", "islands", "остров", "острова",
        "insel")},
    **{w: "dir:mainland" for w in (
        "mainland", "материк", "материка", "festland")},
    **{w: "dir:divorced" for w in (
        "divorced", "разведённый", "разведенный",
        "разведённая", "разведенная", "разведённые",
        "geschieden", "geschiedene")},
    **{w: "dir:free" for w in ("idle", "vacant")},
    **{w: "dir:frozen" for w in (
        "frozen", "замороженный", "замороженная",
        "замороженные", "gefroren", "gefrorene")},
    **{w: "dir:melted" for w in (
        "melted", "растаявший", "растаявшая",
        "растаявшие", "geschmolzen", "geschmolzene")},
    **{w: "dir:accurate" for w in ("accurate",)},
    **{w: "dir:inaccurate" for w in (
        "inaccurate", "неточный", "неточная",
        "неточные", "ungenau", "ungenaue")},
    **{w: "dir:identical" for w in (
        "identical", "одинаковый", "одинаковая",
        "одинаковые")},
    **{w: "dir:dissimilar" for w in (
        "dissimilar", "непохожий", "непохожая",
        "непохожие", "unähnlich", "unaehnlich")},
    **{w: "dir:equal" for w in (
        "equal", "равный", "равная", "равные")},
    **{w: "dir:unequal" for w in (
        "unequal", "неравный", "неравная", "неравные")},
    **{w: "dir:different" for w in ("разный", "разная",
        "разные", "verschieden", "verschiedene")},
    **{w: "dir:alone" for w in ("alone", "поодиночке")},
    **{w: "dir:single" for w in ("einzeln", "einzelne")},
    **{w: "dir:multiple" for w in (
        "multiple", "множество", "множества", "mehrfach",
        "mehrfache")},
    **{w: "dir:immigration" for w in (
        "immigration", "иммиграция", "иммиграции",
        "einwanderung")},
    **{w: "dir:emigration" for w in (
        "emigration", "эмиграция", "эмиграции",
        "auswanderung")},
    **{w: "dir:income" for w in ("einnahme", "einnahmen")},
    **{w: "dir:expense" for w in (
        "cost", "costs", "ausgabe", "ausgaben")},
    # Seventeenth-wave axes (2026-12-16): nature/polity/
    # economy/law poles flipped silently: 130/214 probed
    # flips CONFIRMED in at least one layer (predator/prey,
    # acid/alkaline, democracy/dictatorship, monarchy/
    # republic, capitalism/socialism, liberal/conservative,
    # civilian/military, coastal/inland, supply/demand,
    # inflation/deflation, surplus/deficit, wholesale/
    # retail, borrower/lender, creditor/debtor, plaintiff/
    # defendant, sacred/profane, antibody/antigen, vaccine/
    # virus, tropical/polar, volcano/glacier, desert/oasis,
    # river/lake, mountain/valley, forest/steppe, ocean/
    # continent and RU/DE equivalents). Synced between
    # answer_verifier and verifier; derivation shares the
    # answer vocabulary. Ubiquitous poles stay unlabelled
    # (host, virus, desert, river, mountain, forest, ocean,
    # предложение, военный, разрешённый, heilig); the
    # labelled partner abstains the flip both ways.
    **{w: "dir:predator" for w in (
        "predator", "predators", "хищник", "хищника",
        "хищники", "räuber", "raeuber")},
    **{w: "dir:prey" for w in (
        "prey", "добыча", "добычи", "beute")},
    **{w: "dir:parasite" for w in (
        "parasite", "parasites", "паразит", "паразита",
        "паразиты", "parasit", "parasiten")},
    **{w: "dir:acid" for w in (
        "acid", "acids", "кислота", "кислоты", "säure",
        "saeure")},
    **{w: "dir:alkaline" for w in (
        "alkaline", "щёлочь", "щелочь", "щёлочи", "щелочи",
        "lauge")},
    **{w: "dir:democracy" for w in (
        "democracy", "демократия", "демократии",
        "demokratie")},
    **{w: "dir:dictatorship" for w in (
        "dictatorship", "диктатура", "диктатуры",
        "diktatur")},
    **{w: "dir:monarchy" for w in (
        "monarchy", "монархия", "монархии", "monarchie")},
    **{w: "dir:republic" for w in (
        "republic", "республика", "республики", "republik")},
    **{w: "dir:capitalism" for w in (
        "capitalism", "капитализм", "капитализма",
        "kapitalismus")},
    **{w: "dir:socialism" for w in (
        "socialism", "социализм", "социализма",
        "sozialismus")},
    **{w: "dir:liberal" for w in ("liberal", "liberals")},
    **{w: "dir:conservative" for w in (
        "conservative", "conservatives")},
    **{w: "dir:civilian" for w in (
        "civilian", "civilians", "гражданский",
        "гражданская", "гражданские", "zivil", "zivile")},
    **{w: "dir:military" for w in ("militärisch",)},
    **{w: "dir:coastal" for w in ("coastal",)},
    **{w: "dir:inland" for w in ("inland",)},
    **{w: "dir:demand" for w in (
        "demand", "спрос", "спроса", "nachfrage")},
    **{w: "dir:supply" for w in ("supply",)},
    **{w: "dir:inflation" for w in (
        "inflation", "инфляция", "инфляции")},
    **{w: "dir:deflation" for w in (
        "deflation", "дефляция", "дефляции")},
    **{w: "dir:surplus" for w in (
        "surplus", "излишек", "излишка", "überschuss",
        "ueberschuss")},
    **{w: "dir:deficit" for w in (
        "deficit", "дефицит", "дефицита", "defizit")},
    **{w: "dir:wholesale" for w in ("wholesale",)},
    **{w: "dir:retail" for w in ("retail",)},
    **{w: "dir:borrower" for w in (
        "borrower", "borrowers", "заёмщик", "заемщик",
        "заёмщика", "заемщика", "schuldner")},
    **{w: "dir:lender" for w in (
        "lender", "lenders", "кредитор", "кредитора",
        "кредиторы", "gläubiger", "glaeubiger")},
    **{w: "dir:creditor" for w in ("creditor", "creditors")},
    **{w: "dir:debtor" for w in ("debtor", "debtors")},
    **{w: "dir:plaintiff" for w in (
        "plaintiff", "plaintiffs", "истец", "истца",
        "истцы", "kläger", "klaeger")},
    **{w: "dir:defendant" for w in (
        "defendant", "defendants", "ответчик", "ответчика",
        "ответчики", "beklagter", "beklagte")},
    **{w: "dir:sacred" for w in (
        "sacred", "священный", "священная", "священные")},
    **{w: "dir:profane" for w in (
        "profane", "мирской", "мирская", "мирские",
        "weltlich", "weltliche")},
    **{w: "dir:antibody" for w in ("antibody", "antibodies")},
    **{w: "dir:antigen" for w in ("antigen", "antigens")},
    **{w: "dir:vaccine" for w in ("vaccine", "vaccines")},
    **{w: "dir:tropical" for w in ("tropical",)},
    **{w: "dir:polar" for w in ("polar",)},
    **{w: "dir:volcano" for w in (
        "volcano", "volcanoes", "вулкан", "вулкана",
        "вулканы", "vulkan", "vulkane")},
    **{w: "dir:glacier" for w in (
        "glacier", "glaciers", "ледник", "ледника",
        "ледники", "gletscher")},
    **{w: "dir:oasis" for w in (
        "oasis", "оазис", "оазиса", "оазисы", "oase")},
    **{w: "dir:lake" for w in (
        "lake", "lakes", "озеро", "озера")},
    **{w: "dir:valley" for w in (
        "valley", "valleys", "долина", "долины", "tal")},
    **{w: "dir:steppe" for w in (
        "steppe", "степь", "степи")},
    **{w: "dir:continent" for w in (
        "continent", "continents", "континент",
        "континента", "континенты", "kontinent")},
    **{w: "dir:majority" for w in ("mehrheit",)},
    **{w: "dir:minority" for w in ("minderheit",)},
    **{w: "dir:urban" for w in ("städtisch", "staedtisch")},
    **{w: "dir:rural" for w in ("ländlich", "laendlich")},
    **{w: "dir:profit" for w in ("gewinn",)},
    **{w: "dir:loss" for w in ("verlust",)},
    **{w: "dir:employer" for w in ("arbeitgeber",)},
    **{w: "dir:employee" for w in ("arbeitnehmer",)},
    **{w: "dir:landlord" for w in (
        "арендодатель", "арендодателя", "vermieter")},
    **{w: "dir:tenant" for w in (
        "арендатор", "арендатора", "mieter")},
    **{w: "dir:forbidden" for w in (
        "запрещённый", "запрещенный", "запрещённая",
        "запрещенная", "запрещённые", "запрещенные")},
    # Eighteenth-wave axes (2026-12-16): health/role/tech/
    # energy poles flipped silently: 70/156 probed flips
    # CONFIRMED in all three layers (sober/drunk,
    # vaccinated/unvaccinated, infected/immune, benign/
    # malignant, systolic/diastolic, artery/vein,
    # graduate/undergraduate, driver/passenger, takeoff/
    # landing, software/hardware, encryption/decryption,
    # solar/nuclear, renewable/fossil, drought/flood,
    # childhood/adulthood, friendship/rivalry and RU/DE
    # equivalents; sieg/niederlage lacked the won/lost
    # labels). Synced between answer_verifier and
    # verifier; derivation shares the answer vocabulary.
    # Open nouns from the probe (bridge/tunnel, muscle/
    # bone, exam/holiday, lecture/seminar, highway/
    # sidewalk, harbor/airport, diamond/coal, paper/
    # cardboard) stay unlabelled by design.
    **{w: "dir:sober" for w in (
        "sober", "трезвый", "трезвая", "трезвые",
        "nüchtern", "nuechtern")},
    **{w: "dir:drunk" for w in (
        "drunk", "пьяный", "пьяная", "пьяные",
        "betrunken")},
    **{w: "dir:vaccinated" for w in (
        "vaccinated", "привитый", "привитая", "привитые",
        "geimpft", "geimpfte")},
    **{w: "dir:unvaccinated" for w in (
        "unvaccinated", "непривитый", "непривитая",
        "непривитые", "ungeimpft", "ungeimpfte")},
    **{w: "dir:infected" for w in (
        "infected", "заражённый", "зараженный",
        "заражённая", "зараженная", "заражённые",
        "зараженные", "infiziert", "infizierte")},
    **{w: "dir:immune" for w in (
        "immune", "иммунный", "иммунная", "иммунные",
        "immun", "immune")},
    **{w: "dir:benign" for w in (
        "benign", "доброкачественный",
        "доброкачественная", "доброкачественные",
        "gutartig", "gutartige")},
    **{w: "dir:malignant" for w in (
        "malignant", "злокачественный",
        "злокачественная", "злокачественные",
        "bösartig", "boesartig", "bösartige",
        "boesartige")},
    **{w: "dir:systolic" for w in (
        "systolic", "систолический", "систолическая",
        "систолические", "systolisch", "systolische")},
    **{w: "dir:diastolic" for w in (
        "diastolic", "диастолический",
        "диастолическая", "диастолические",
        "diastolisch", "diastolische")},
    **{w: "dir:artery" for w in (
        "artery", "arteries", "артерия", "артерии",
        "arterie", "arterien")},
    **{w: "dir:vein" for w in (
        "vein", "veins", "вена", "вены", "vene",
        "venen")},
    **{w: "dir:graduate" for w in (
        "graduate", "graduates", "выпускник",
        "выпускники", "absolvent", "absolventen")},
    **{w: "dir:undergraduate" for w in (
        "undergraduate", "undergraduates", "студент",
        "студенты", "bachelorstudent")},
    **{w: "dir:driver" for w in (
        "driver", "drivers", "водитель", "водителя",
        "водители", "fahrer")},
    **{w: "dir:passenger" for w in (
        "passenger", "passengers", "пассажир",
        "пассажира", "пассажиры", "passagier",
        "passagiere")},
    **{w: "dir:takeoff" for w in (
        "takeoff", "взлёт", "взлет", "взлёта", "взлета")},
    **{w: "dir:landing" for w in (
        "landing", "landings", "посадка", "посадки",
        "landung", "landungen")},
    **{w: "dir:software" for w in ("software",)},
    **{w: "dir:hardware" for w in ("hardware",)},
    **{w: "dir:encryption" for w in (
        "encryption", "шифрование", "шифрования",
        "verschlüsselung", "verschluesselung")},
    **{w: "dir:decryption" for w in (
        "decryption", "расшифровка", "расшифровки",
        "entschlüsselung", "entschluesselung")},
    **{w: "dir:solar" for w in ("solar",)},
    **{w: "dir:nuclear" for w in (
        "nuclear", "ядерный", "ядерная", "ядерные",
        "atomar", "atomare")},
    **{w: "dir:renewable" for w in (
        "renewable", "возобновляемый",
        "возобновляемая", "возобновляемые",
        "erneuerbar", "erneuerbare")},
    **{w: "dir:fossil" for w in (
        "fossil", "ископаемый", "ископаемая",
        "ископаемые")},
    **{w: "dir:drought" for w in (
        "drought", "droughts", "засуха", "засухи",
        "dürre", "duerre")},
    **{w: "dir:flood" for w in (
        "flood", "floods", "наводнение", "наводнения",
        "hochwasser")},
    **{w: "dir:childhood" for w in (
        "childhood", "детство", "детства", "kindheit")},
    **{w: "dir:adulthood" for w in (
        "adulthood", "зрелость", "зрелости",
        "erwachsenenalter")},
    **{w: "dir:friendship" for w in (
        "friendship", "дружба", "дружбы",
        "freundschaft")},
    **{w: "dir:rivalry" for w in (
        "rivalry", "соперничество", "соперничества",
        "rivalität", "rivalitaet")},
    **{w: "dir:won" for w in ("sieg",)},
    **{w: "dir:lost" for w in ("niederlage",)},
}
_OVER_UNDER_NUM_RE = re.compile(
    r"(?<!\w)(over|under)\s+(?=\d)", re.IGNORECASE)


def normalize_text(text: str) -> str:
    if type(text) is not str or len(text) > _MAX_TEXT_CHARS or _has_invisible(text):
        return ""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").split())


# Leading zero is a plain decimal (0.004), never a thousands group.
_GROUPED_NUM_RE = re.compile(r"[1-9]\d{0,2}[.,]\d{3}")


def _canonical_num(raw: str, sign: Optional[str] = None) -> str:
    # "1,000" is a thousands group in English and a decimal in
    # Russian; canonicalising the comma to a dot attested it as
    # plain 1, so it confirmed "1 people" evidence (2026-12-16).
    # Keep the grouped spelling its own token: only the same
    # grouping supports it, anything else abstains.
    if _GROUPED_NUM_RE.fullmatch(raw):
        return ("-" if sign == "-" else "") + "grp:" + raw
    cleaned = raw.replace(",", ".")
    try:
        dec = Decimal(cleaned).normalize()
        s = format(dec, "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        s = s or "0"
    except InvalidOperation:
        s = cleaned
    if sign == "-" and s != "0":
        return "-" + s
    return s


def _canonical_unit(raw: str) -> str:
    low = raw.casefold().replace("ё", "е")
    if low.startswith(("токен", "token")):
        return "token"
    return _UNIT_CANON.get(low, low)


def split_sentences(text: str) -> list[str]:
    """Split text into whole sentences without breaking decimals like $0.004."""
    if type(text) is not str or len(text) > _MAX_TEXT_CHARS or _has_invisible(text) or not text.strip():
        return []
    parts: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        chunks = re.split(r"(?<=[.!?;])\s+", line)
        for ch in chunks:
            ch = ch.strip()
            if ch:
                parts.append(ch)
    return parts


def parse_utc(date_str: str) -> Optional[datetime]:
    """Parse timezone-aware ISO-8601 timestamp into UTC. Rejects naive/empty strings."""
    if type(date_str) is not str or len(date_str) > 64 or _has_invisible(date_str) or not date_str.strip():
        return None
    raw = date_str.strip()
    # An explicit offset must be stated: naive/bare dates carry no zone
    # to attest. The spelling itself is judged by the central contract
    # (normalize_dt), which refuses the twin spellings bare
    # fromisoformat attested here -- arbitrary separators, overprecise
    # fractions, overflowing offset components ("+00:60" carried to
    # +01:00), week dates without a weekday, misplaced fractions and
    # the RFC 3339 unknown offset "-00:00" (2026-12-16).
    if not (raw.endswith(("Z", "z")) or re.search(
            # Time part required before the offset: a bare date's own
            # "-16" tail is not an offset.
            r"[Tt ]\d.*[+-]\d{2}(?::?\d{2})?(?::?\d{2})?$", raw)):
        return None
    from core.datetime_utils import normalize_dt
    return normalize_dt(raw)


def _content_stems(text: str) -> set[str]:
    if type(text) is not str or _has_invisible(text):
        return set()
    norm = text.casefold().replace("ё", "е")
    tokens = re.findall(r"[a-zа-я0-9]+", norm)
    stems: set[str] = set()
    for tok in tokens:
        if len(tok) < 3 or tok in _STOPWORDS or tok.isdigit():
            continue
        if _NEG_RE.fullmatch(tok) or _MODAL_RE.fullmatch(tok):
            continue
        stems.add(tok[:6])
    return stems


def _extractive_tokens(text: str) -> list[str]:
    """Ordered word tokens for the no-NLI extractive check.

    NFC only: decomposed and precomposed spellings of the same word
    match, but NFKC twins stay distinct -- "10\\u00b2" must not tokenise
    as "102", a fullwidth respelling must not attest as the plain word.
    Case and \\u0451/\\u0435 fold, as elsewhere in this module.
    """
    if type(text) is not str or _has_invisible(text):
        return []
    norm = unicodedata.normalize("NFC", text).casefold().replace("ё", "е")
    return word_tokens(norm)


def _token_match(answer_tok: str, span_tok: str) -> bool:
    """Exact token, or a substitution the deterministic canon proves.

    Unit spellings (km/kilometres, sec/seconds) and direction words
    (rose/increased, \\u0432\\u044b\\u0440\\u043e\\u0441/\\u0443\\u0432\\u0435\\u043b\\u0438\\u0447\\u0438\\u043b\\u0441\\u044f) already canonicalise to one value
    for the critical-token checks; matching them positionally attests
    no more than those checks do. Anything else -- an entity, a drug,
    a synonym outside the canon -- must match verbatim.
    """
    if answer_tok == span_tok:
        return True
    unit = _UNIT_CANON.get(answer_tok)
    if unit is not None and unit == _UNIT_CANON.get(span_tok):
        return True
    direction = _DIRECTION_WORDS.get(answer_tok)
    if direction is not None and direction == _DIRECTION_WORDS.get(span_tok):
        return True
    # Same modality family, different inflection (planned/planning):
    # the symmetric modality check already canonicalises these.
    return bool(
        _MODAL_RE.fullmatch(answer_tok)
        and _MODAL_RE.fullmatch(span_tok)
        and _modality_families({answer_tok})
        == _modality_families({span_tok}))


def _is_extractive(answer: str, span: str,
                   span_pairs: frozenset = frozenset()) -> bool:
    """True iff every answer token occurs in the span, in order.

    Words may be dropped (a shorter extract of the sentence) but never
    added, substituted or reordered: that is the strongest claim a
    deterministic tier without semantics can honestly attest. Role
    reversal ("Bob hired Alice" on "Alice hired Bob") and entity or
    synonym substitution all fail; paraphrase needs the NLI tier.
    Articles may be added ("north of the station" extracting
    "north of Hamburg station"); they carry no entity.
    """
    raw_needle = [tok for tok in _extractive_tokens(answer)
                  if tok not in ("the", "a", "an")]
    # A copula before a modality word is inflection, not content:
    # "Alpha is planning the release" extracts "Alpha planned the
    # release". A copula elsewhere stays ("was CEO" -> "is CEO"
    # must not attest a tense change).
    needle = [
        tok for i, tok in enumerate(raw_needle)
        if not (tok in ("is", "are", "was", "were", "be", "been")
                and i + 1 < len(raw_needle)
                and _MODAL_RE.fullmatch(raw_needle[i + 1]))]
    if not needle:
        return False
    haystack = iter(_extractive_tokens(span))
    prev = ""
    for tok in needle:
        # "12 euros" extracting "\\u20ac12": the currency symbol is not a
        # word token, so the unit word has no span token to match --
        # but the (number, unit) pair is attested in the span, which
        # is exactly what the critical check already proved.
        unit = _UNIT_CANON.get(tok)
        if unit is not None and prev[:1].isdigit() and (
                _canonical_num(prev), unit) in span_pairs:
            prev = tok
            continue
        if not any(_token_match(tok, cand) for cand in haystack):
            return False
        prev = tok
    return True


@dataclass(frozen=True)
class CriticalTokens:
    numbers: frozenset[str]
    dates: frozenset[str]
    tech_ids: frozenset[str]
    units: frozenset[str]
    num_unit_pairs: frozenset[tuple[str, str]]
    negations: frozenset[str]
    modalities: frozenset[str]
    times: frozenset[str] = frozenset()
    comparators: frozenset[str] = frozenset()
    directions: frozenset[str] = frozenset()


def extract_critical(text: str) -> CriticalTokens:
    if type(text) is not str or len(text) > _MAX_TEXT_CHARS or _has_invisible(text):
        return CriticalTokens(frozenset(), frozenset(), frozenset(), frozenset(), frozenset(), frozenset(), frozenset())
    # Non-decimal numeric glyphs are exact quantities of their own:
    # NFKC rewrote "10\\u00b2 mg" as "102 mg" and "\\u00bd" as "1\\u20442",
    # so a plain-number answer confirmed a dose the source never
    # stated (2026-12-17). Park each such glyph as its own token
    # before NFKC; the same spelling still matches itself, any other
    # spelling abstains. Decimal digits (incl. fullwidth) keep folding.
    if any(unicodedata.category(ch) in ("No", "Nl") for ch in set(text)):
        text = "".join(
            f" glyph{ord(ch):04x} "
            if unicodedata.category(ch) in ("No", "Nl") else ch
            for ch in text)
    text = unicodedata.normalize("NFKC", text)
    calendar: set[str] = set()
    number_words: set[str] = set()
    word_units: set[str] = set()
    directions: set[str] = set()
    for raw_word in word_tokens(text, include_digits=False):
        w = raw_word.casefold().replace("ё", "е")
        if _MARK_BEARING_WORD.search(w):
            # Dictionary words are plain-spelled; a stray combining
            # mark must not hide "five"/"march" from the lookup
            # (NFKC above composes fi\u0301ve to f\u00edve, so strip
            # marks after NFD).  Both spellings are looked up, so
            # honest märz/café forms keep matching their own keys;
            # Indic/Thai tokens match no entry either way.
            stripped = "".join(
                c for c in unicodedata.normalize("NFD", w)
                if not unicodedata.category(c).startswith("M"))
            if stripped != w and not any(
                    w in d for d in (_MONTH_WORDS, _WEEKDAY_WORDS,
                                     _DIRECTION_WORDS, _NUMBER_WORDS,
                                     _UNIT_CANON)):
                w = stripped
        if w in _MONTH_WORDS:
            calendar.add(f"month:{_MONTH_WORDS[w]}")
        elif w in _WEEKDAY_WORDS:
            calendar.add(f"weekday:{_WEEKDAY_WORDS[w]}")
        if w in _DIRECTION_WORDS:
            directions.add(_DIRECTION_WORDS[w])
        if w in _NUMBER_WORDS:
            number_words.add(str(_NUMBER_WORDS[w]))
        if w in _UNIT_CANON:
            word_units.add(_UNIT_CANON[w])
        elif w.startswith(("токен", "token")):
            word_units.add("token")
    dates = frozenset(_DATE_RE.findall(text)) | calendar
    no_dates = _DATE_RE.sub(" ", text)

    tech_ids = frozenset(m.casefold() for m in _TECH_ID_RE.findall(no_dates))

    pairs: set[tuple[str, str]] = set()
    for pattern in (_PAIR_PREFIX_RE, _PAIR_SUFFIX_SYM_RE, _PAIR_SUFFIX_ALPHA_RE):
        for m in pattern.finditer(no_dates):
            pairs.add((
                _canonical_num(m.group("num"), m.group("sign")),
                _canonical_unit(m.group("unit")),
            ))

    units: set[str] = {u for _, u in pairs} | word_units
    for m in _STANDALONE_UNIT_SYM_RE.finditer(no_dates):
        units.add(_canonical_unit(m.group("unit")))

    numbers: set[str] = {n for n, _ in pairs}
    # Mask already-captured prefix currency pairs so -$0.004 does not also emit bare +0.004
    masked = _PAIR_PREFIX_RE.sub(" ", no_dates)
    for m in _BARE_NUM_RE.finditer(masked):
        numbers.add(_canonical_num(m.group("num"), m.group("sign")))

    numbers |= number_words
    # Ordinals and ranges state exact quantities the bare-number
    # scan never emitted: "the 1st of 10" confirmed "the 2nd of
    # 10", "1-й из 10" confirmed "2-й", and "10-12" emitted no
    # number at all, confirming a bare "10" (2026-12-16).
    for m in re.finditer(r"(?<!\w)(\d+)(?:st|nd|rd|th)(?!\w)",
                         no_dates, re.IGNORECASE):
        numbers.add(f"ord:{int(m.group(1))}")
    for m in re.finditer(r"(?<!\w)(\d+)-[йяею](?!\w)", no_dates):
        numbers.add(f"ord:{int(m.group(1))}")
    for m in re.finditer(r"(?<![\w.,])(\d+)\s*[-–—]\s*(\d+)(?![\w])",
                         no_dates):
        numbers.add(f"range:{int(m.group(1))}-{int(m.group(2))}")
    # A roman numeral after chapter/глава is an exact identifier:
    # "Chapter X lists 10" confirmed "Chapter V lists 10".
    for m in re.finditer(
            r"(?i)(?:chapter|section|part|глава|раздел|часть)\s+"
            r"([IVXLCDM]+)(?!\w)", no_dates):
        numbers.add(f"roman:{m.group(1).upper()}")

    times = frozenset(
        f"{int(m.group('h')):02d}:{m.group('m')}"
        + (f":{m.group('s')}" if m.group("s") else "")
        + (m.group("ampm").replace(".", "").casefold()
           if m.group("ampm") else "")
        for m in _TIME_RE.finditer(text)
    )
    comparators = frozenset(
        _COMPARATOR_CANON.get(
            " ".join(m.group(1).casefold().replace("ё", "е").split()),
            " ".join(m.group(1).casefold().replace("ё", "е").split()),
        )
        for m in _COMPARATOR_RE.finditer(text)
    )

    negations = frozenset(
        m.group(1).casefold().replace("ё", "е") for m in _NEG_RE.finditer(text)
    )
    modalities = frozenset(
        m.group(1).casefold().replace("ё", "е") for m in _MODAL_RE.finditer(text)
    )

    return CriticalTokens(
        numbers=frozenset(numbers),
        dates=dates,
        tech_ids=tech_ids,
        units=frozenset(units),
        num_unit_pairs=frozenset(pairs),
        negations=negations,
        modalities=modalities,
        times=times,
        comparators=comparators,
        directions=frozenset(directions) | frozenset(
            "dir:above" if m.group(1).casefold() == "over" else "dir:below"
            for m in _OVER_UNDER_NUM_RE.finditer(text)
        ),
    )


class HighlanderVerifier:
    """Two-Tier Verifier for Highlander Agent v6."""

    def __init__(
        self,
        owner_scope: str = "velan:highlander_dev",
        nli_checker: Optional[NLIChecker] = None,
        nli_entailment_threshold: float = 0.70,
        nli_contradiction_threshold: float = 0.70,
        min_lexical_overlap: float = 1.0,
    ) -> None:
        if not _plain_id(owner_scope):
            raise ValueError("owner_scope must be a plain visible identifier")
        if nli_checker is not None and not callable(nli_checker):
            raise ValueError("nli_checker must be callable or None")
        self.owner_scope = owner_scope
        self.nli_checker = nli_checker
        self.nli_entailment_threshold = _threshold(nli_entailment_threshold, "nli_entailment_threshold")
        self.nli_contradiction_threshold = _threshold(nli_contradiction_threshold, "nli_contradiction_threshold")
        self.min_lexical_overlap = _threshold(min_lexical_overlap, "min_lexical_overlap")

    def is_eligible(self, src: Source) -> bool:
        """Only untainted, verified, primary sources within owner_scope are evidence.

        Exact plain types throughout: a str subclass with lying __eq__ must
        not attest a foreign scope/status/tier as the real one, and an
        invisible/blank twin id or text is not evidence.
        """
        return (
            type(src) is Source
            and _plain_id(src.source_id)
            and _plain_text(src.text)
            and type(src.owner_scope) is str
            and src.owner_scope == self.owner_scope
            and src.primary is True
            and type(src.evidence_tier) is str
            and src.evidence_tier == "primary"
            and type(src.status) is str
            and src.status == "verified"
            and src.tainted is False
            and (src.date == "" or (type(src.date) is str and len(src.date) <= 64 and not _has_invisible(src.date)))
            and (src.conflict_key == "" or _plain_id(src.conflict_key))
            and (src.supersedes == "" or _plain_id(src.supersedes))
        )

    @staticmethod
    def _match_whole_sentence_span(quote: str, source_text: str) -> Optional[str]:
        """Return matched whole sentence(s) if quote matches 1+ contiguous whole sentences.

        Linear scan, not span re-joining: re-joining and re-normalising
        sentences[i:j+1] for every (i, j) made a long verbatim quote
        quadratic (140k chars took ~7s, 2026-12-17). Normalising each
        sentence once and joining with single spaces reproduces
        normalize_text of any span (the joining space blocks NFKC
        composition across the boundary), so a span matches iff q_norm
        occurs in the joined normalisation with only _PUNCT_EDGE
        characters between the occurrence and the span's sentence
        boundaries. The first match wins, as before: smallest start
        sentence, then smallest end sentence; empty/all-punctuation
        sentences before the occurrence are part of that first span.
        """
        q_norm = normalize_text(quote).strip(_PUNCT_EDGE)
        if not q_norm:
            return None
        sentences = split_sentences(source_text)
        if not sentences:
            return None
        norms = [normalize_text(s) for s in sentences]
        # Non-empty normalised sentences joined by single spaces, with
        # each part's [start, end) offsets in the joined string.
        part_sentence: list[int] = []
        starts: list[int] = []
        ends: list[int] = []
        pos = 0
        for idx, norm in enumerate(norms):
            if not norm:
                continue
            if part_sentence:
                pos += 1  # the joining space
            part_sentence.append(idx)
            starts.append(pos)
            pos += len(norm)
            ends.append(pos)
        if not part_sentence:
            return None
        joined_all = " ".join(norms[idx] for idx in part_sentence)
        # left_limit[idx]: smallest i <= idx whose sentences i..idx-1 are
        # all transparent (empty or all _PUNCT_EDGE), so a span starting
        # at i strips to the same text as one starting at idx.
        left_limit = [0] * len(sentences)
        limit = 0
        for idx, norm in enumerate(norms):
            if idx and not (not norms[idx - 1]
                            or all(c in _PUNCT_EDGE for c in norms[idx - 1])):
                limit = idx
            left_limit[idx] = limit
        best: Optional[tuple[int, int]] = None
        search_from = 0
        while True:
            s = joined_all.find(q_norm, search_from)
            if s < 0:
                break
            e = s + len(q_norm)
            search_from = s + 1
            p = bisect_right(starts, s) - 1
            if p < 0 or s >= ends[p]:
                continue
            if any(c not in _PUNCT_EDGE for c in joined_all[starts[p]:s]):
                continue
            q = bisect_right(starts, e - 1) - 1
            if q < p or e > ends[q]:
                continue
            if any(c not in _PUNCT_EDGE for c in joined_all[e:ends[q]]):
                continue
            cand = (left_limit[part_sentence[p]], part_sentence[q])
            if best is None or cand < best:
                best = cand
                if best[0] == 0:
                    # Later occurrences end no earlier, so none can
                    # beat (0, this end) lexicographically.
                    break
        if best is None:
            return None
        return " ".join(sentences[best[0] : best[1] + 1])

    def verify_quote_answer(
        self,
        answer: str,
        quote: str,
        sources: Sequence[Source],
    ) -> VerificationResult:
        """Verify answer against a verbatim whole-sentence quote from eligible primary sources."""
        if type(answer) is not str or type(quote) is not str:
            return VerificationResult("UNKNOWN", "ERR_EMPTY_INPUT")
        if len(answer) > _MAX_TEXT_CHARS or len(quote) > _MAX_TEXT_CHARS:
            return VerificationResult("UNKNOWN", "ERR_INPUT_TOO_LARGE")
        if _has_invisible(answer) or _has_invisible(quote):
            return VerificationResult("UNKNOWN", "ERR_INVISIBLE_INPUT")
        if len(answer.strip()) < 2 or len(quote.strip()) < 3:
            return VerificationResult("UNKNOWN", "ERR_EMPTY_INPUT")
        if type(sources) not in (list, tuple) or len(sources) > _MAX_SOURCES:
            return VerificationResult("UNKNOWN", "ERR_INVALID_SOURCES")
        eligible_sources = [s for s in sources if self.is_eligible(s)]
        if len({s.source_id for s in eligible_sources}) != len(eligible_sources):
            return VerificationResult("UNKNOWN", "ERR_DUPLICATE_SOURCE_ID")
        if not eligible_sources:
            return VerificationResult("UNKNOWN", "ERR_NO_ELIGIBLE_PRIMARY_SOURCE")

        matched_src: Optional[Source] = None
        matched_span: Optional[str] = None
        partial_found = False

        q_norm_raw = normalize_text(quote)
        for src in eligible_sources:
            span = self._match_whole_sentence_span(quote, src.text)
            if span is not None:
                matched_src = src
                matched_span = span
                break
            if q_norm_raw and q_norm_raw in normalize_text(src.text):
                partial_found = True

        if matched_src is None or matched_span is None:
            reason = (
                "ERR_QUOTE_NOT_WHOLE_SENTENCE"
                if partial_found
                else "ERR_QUOTE_NOT_FOUND_IN_PRIMARY"
            )
            return VerificationResult("UNKNOWN", reason)

        # Tier 1: Deterministic critical token & polarity checks
        a_tok = extract_critical(answer)
        q_tok = extract_critical(matched_span)

        if not (a_tok.dates <= q_tok.dates):
            return VerificationResult("UNKNOWN", "ERR_DATE_MISMATCH")
        if not (a_tok.tech_ids <= q_tok.tech_ids):
            return VerificationResult("UNKNOWN", "ERR_ID_MISMATCH")
        if not (a_tok.num_unit_pairs <= q_tok.num_unit_pairs):
            return VerificationResult("UNKNOWN", "ERR_NUM_UNIT_PAIR_MISMATCH")
        if not (a_tok.units <= q_tok.units):
            return VerificationResult("UNKNOWN", "ERR_UNIT_MISMATCH")
        if not (a_tok.numbers <= q_tok.numbers):
            return VerificationResult("UNKNOWN", "ERR_NUMBER_MISMATCH")
        if not (a_tok.times <= q_tok.times):
            return VerificationResult("UNKNOWN", "ERR_TIME_MISMATCH")
        # Comparator may narrow (keep one of two bounds) but never flip,
        # appear from nowhere, or vanish entirely.
        if not (a_tok.comparators <= q_tok.comparators) or (
                q_tok.comparators and not a_tok.comparators):
            return VerificationResult("UNKNOWN", "ERR_COMPARATOR_MISMATCH")
        # A bound comparator (at least/more than/…) may narrow to one
        # of two bounds, but dropping the only bound while a temporal
        # comparator survives widens the claim: "at least 5 improved
        # after treatment" confirmed "5 improved after treatment"
        # because the surviving "after" masked the vanish check
        # (probe 2026-12-17; "at most" was caught only via quant:many).
        _bounds = {"at_least", "at_most", "more", "less", "exactly",
                   "approx", "nearly"}
        if (q_tok.comparators & _bounds) and not (
                a_tok.comparators & _bounds):
            return VerificationResult("UNKNOWN", "ERR_COMPARATOR_MISMATCH")
        # Same rule for direction axes: narrow, never flip/invent/vanish.
        if not (a_tok.directions <= q_tok.directions) or (
                q_tok.directions and not a_tok.directions):
            return VerificationResult("UNKNOWN", "ERR_DIRECTION_MISMATCH")

        # Scope qualifiers must match exactly, never narrow: dropping
        # "some/all/most/few", "except/unless", "only" or a frequency
        # pole widens the claim ("some patients improved after
        # treatment" -> "patients improved after treatment"), and the
        # direction/comparator vanish checks only fired when *every*
        # such token vanished, so a surviving "after"/"patients" pole
        # masked the dropped qualifier (probe 2026-12-17, 11/13
        # widened extracts CONFIRMED). Inventing a qualifier narrows
        # to a claim the source never made; both abstain.
        def _scope(tok) -> frozenset:
            return frozenset(
                d for d in tok.directions
                if d.startswith(("quant:", "scope:"))
                or d in ("dir:always", "dir:sometimes", "dir:often",
                         "dir:rarely", "dir:usually",
                         # Probability/degree qualifiers (2026-12-17):
                         # "likely improves after…" / "barely works
                         # after…" confirmed the widened certainty
                         # claim, masked by the surviving "after".
                         "dir:likely", "dir:unlikely",
                         "dir:barely", "dir:hardly",
                         # "temporarily improved after…" dropped
                         # its time limit the same way (2026-12-17).
                         "dir:temporary",
                         # Statistic/population scope (2026-12-17):
                         # "improved by 5 on average / a median of
                         # 5" and "works in adults/children"
                         # confirmed the widened exact/universal
                         # claim; poles existed but direction
                         # narrowing allowed the drop (probe 12/12).
                         "dir:average", "dir:median",
                         "dir:adults", "dir:children",
                         # Sex scope (2026-12-17): "works in
                         # women after meals" confirmed the
                         # widened "works after meals"; poles
                         # existed but narrowing allowed the drop.
                         "dir:women", "dir:men",
                         "dir:female", "dir:male",
                         # "works in boys/girls after meals"
                         # confirmed the widened claim the same
                         # way (probe 2026-12-17, 24/26).
                         "dir:boys", "dir:girls",
                         # "improved the primary/secondary
                         # endpoint after meals" confirmed the
                         # widened endpoint claim (same probe).
                         "dir:primary", "dir:secondary",
                         # "in theory the drug works after meals"
                         # confirmed the widened bare claim; the
                         # pole existed but narrowing allowed the
                         # drop (probe 2026-12-17, 16/30).
                         "dir:theory", "dir:approved",
                         # "a single dose works after meals" and
                         # "unpublished data show the drug works
                         # after meals" confirmed the widened bare
                         # claim; poles existed but narrowing
                         # allowed the drop (probe 2026-12-17,
                         # estimate wave residual 2/24).
                         "dir:single", "dir:unpublished",
                         # "works in acute cases after meals"
                         # confirmed the widened bare claim; the
                         # geometry pole existed but narrowing
                         # allowed the drop (probe 2026-12-17).
                         "dir:acute",
                         # "in general the drug works after
                         # meals" confirmed the widened bare
                         # claim; the pole existed but narrowing
                         # allowed the drop (probe 2026-12-17,
                         # hearsay/formal wave 28/36).
                         "dir:general",
                         # "works twice daily after meals" /
                         # frequency-qualified claims confirmed
                         # the widened bare claim the same way;
                         # the poles existed but narrowing
                         # allowed the drop (probe 2026-12-17,
                         # design/blinding wave 20/28).
                         "dir:double", "dir:hourly", "dir:daily",
                         "dir:weekly", "dir:monthly",
                         "dir:yearly",
                         # "works on the composite endpoint
                         # after meals" confirmed the widened
                         # bare claim; the geometry pole existed
                         # but narrowing allowed the drop (probe
                         # 2026-12-17, prospective wave 16/22).
                         "dir:composite",
                         # "works in animals / permanently
                         # after meals" confirmed the widened
                         # bare claim; the poles existed (and
                         # dir:temporary was already exact)
                         # but narrowing allowed the drop
                         # (probe 2026-12-17, therapy/stage
                         # wave 27/69).
                         "dir:animal", "dir:permanent",
                         # "works full-time/remotely, wages in
                         # real terms after March" confirmed the
                         # widened bare claim; poles existed but
                         # narrowing allowed the drop
                         # (probe 2026-12-17, finance wave 40/47).
                         "dir:full", "dir:remote", "dir:real",
                         # Housing/schedule poles (2026-12-17,
                         # probe 13/20): "rent warm/cold",
                         # "valid on weekdays" confirmed the
                         # widened bare claim the same way.
                         "dir:warm", "dir:cold",
                         "dir:weekday", "dir:weekend",
                         # Age/quantity bound (same probe):
                         # "children under 12 / adults over
                         # 65" confirmed the unbounded claim;
                         # dir:below/above poles existed for
                         # over/under+number but narrowing
                         # allowed the drop.
                         "dir:below", "dir:above",
                         # Travel/food/tech poles (2026-12-17,
                         # probe 30/30): online/offline/winter/
                         # fresh/frozen/multiple/direct_ru
                         # drops confirmed the widened claim.
                         "dir:online", "dir:offline",
                         "dir:winter", "dir:fresh",
                         "dir:frozen", "dir:multiple",
                         "dir:direct_ru")
            ) | (frozenset({"only"}) if "only" in tok.comparators
                 else frozenset())
        if _scope(a_tok) != _scope(q_tok):
            return VerificationResult("UNKNOWN", "ERR_SCOPE_MISMATCH")

        # Symmetric negation polarity check
        if q_tok.negations and not a_tok.negations:
            return VerificationResult("UNKNOWN", "ERR_NEGATION_DROPPED")
        if a_tok.negations and not q_tok.negations:
            return VerificationResult("UNKNOWN", "ERR_NEGATION_HALLUCINATED")

        # Symmetric modality check (docstring promise): dropped
        # modality abstains, and modality invented by the answer --
        # "Alpha will be the owner" / "the planned owner" on a plain
        # "Alpha is the owner" source -- is not attested either
        # (2026-12-16).  Families, not raw forms: planned ~ planning
        # is the same modality, planned vs might is a swap.
        # Families must match exactly, not merely overlap: dropping
        # one of two modalities ("may be the planned owner" ->
        # "the planned owner", "will possibly" -> "will") is still
        # dropping modality (2026-12-16).  Hallucinated first, so a
        # swapped modality keeps its established reason.
        if _modality_families(a_tok.modalities) - \
                _modality_families(q_tok.modalities):
            return VerificationResult(
                "UNKNOWN", "ERR_MODALITY_HALLUCINATED")
        if _modality_families(q_tok.modalities) - \
                _modality_families(a_tok.modalities):
            return VerificationResult("UNKNOWN", "ERR_MODALITY_DROPPED")

        # Tier 2: Optional NLI semantic entailment check
        if self.nli_checker is not None:
            try:
                nli = self.nli_checker(matched_span, answer)
            except Exception:
                return VerificationResult("UNKNOWN", "ERR_NLI_CHECKER_FAILED", matched_quote=matched_span)
            if (
                type(nli) is not NLIResult
                or type(nli.label) is not str
                or nli.label not in ("entailment", "contradiction", "neutral")
                or type(nli.score) not in (int, float)
                or not math.isfinite(nli.score)
                or not 0 <= nli.score <= 1
            ):
                return VerificationResult("UNKNOWN", "ERR_NLI_RESULT_INVALID", matched_quote=matched_span)
            if nli.label == "contradiction" and nli.score >= self.nli_contradiction_threshold:
                return VerificationResult(
                    "CONTRADICTED",
                    "ERR_NLI_CONTRADICTION",
                    verified_source_ids=(matched_src.source_id,),
                    matched_quote=matched_span,
                    nli_result=nli,
                )
            if nli.label != "entailment" or nli.score < self.nli_entailment_threshold:
                return VerificationResult(
                    "UNKNOWN",
                    "ERR_NLI_NOT_ENTAILED",
                    matched_quote=matched_span,
                    nli_result=nli,
                )
            return VerificationResult(
                "CONFIRMED",
                "OK_VERIFIED_NLI",
                verified_source_ids=(matched_src.source_id,),
                matched_quote=matched_span,
                nli_result=nli,
            )

        # Tier 1 fallback when NLI is absent: extractive grounding only.
        # The old content-stem overlap ratio (>= 0.50) attested entity
        # substitution and role reversal, because most stems still
        # matched; no ratio below 1.0 separates a paraphrase from a
        # swapped entity, and even 1.0 stem overlap attests reordering.
        # So without semantics the answer must be an extract of the
        # matched span: its tokens in order, droppable, never added,
        # substituted or reordered. min_lexical_overlap is retained for
        # call compatibility but can no longer weaken this floor --
        # a caller asking for 0.5 gets abstention, not a false
        # CONFIRMED. Paraphrase confirmation is the NLI tier's job.
        if not _extractive_tokens(answer):
            if not (a_tok.numbers or a_tok.dates or a_tok.tech_ids
                    or a_tok.num_unit_pairs):
                return VerificationResult("UNKNOWN", "ERR_EMPTY_CONTENT")
            return VerificationResult("UNKNOWN", "ERR_UNGROUNDED_ANSWER")
        if not _is_extractive(answer, matched_span, q_tok.num_unit_pairs):
            return VerificationResult("UNKNOWN", "ERR_UNGROUNDED_ANSWER")

        return VerificationResult(
            "CONFIRMED",
            "OK_VERIFIED_TIER1",
            verified_source_ids=(matched_src.source_id,),
            matched_quote=matched_span,
        )

    def resolve_conflicts(
        self,
        sources: Iterable[Source],
    ) -> dict[str, ConflictResolution]:
        """Resolve conflict groups using strict UTC ISO-8601 supersedes DAG.

        Rules:
        1. Only eligible (in-scope, untainted, verified primary) sources participate.
        2. Source B supersedes A iff B.supersedes == A.source_id (same group),
           both have valid timezone-aware ISO timestamps, and UTC(B) > UTC(A).
        3. Only explicitly superseded sources are removed; an independent 3rd
           conflicting source remains active and keeps the group CONTRADICTED.
        """
        if type(sources) not in (list, tuple) or len(sources) > _MAX_SOURCES:
            return {}
        groups: dict[str, list[Source]] = {}
        seen_ids: set[str] = set()
        duplicate_ids: set[str] = set()
        for src in sources:
            if not self.is_eligible(src) or not src.conflict_key:
                continue
            if src.source_id in seen_ids:
                duplicate_ids.add(src.source_id)
            seen_ids.add(src.source_id)
            groups.setdefault(src.conflict_key, []).append(src)
        # A duplicated id cannot supersede or win: identity is ambiguous.
        if duplicate_ids:
            for key in list(groups):
                groups[key] = [s for s in groups[key] if s.source_id not in duplicate_ids]
                if not groups[key]:
                    del groups[key]

        out: dict[str, ConflictResolution] = {}
        for key, group in groups.items():
            by_id = {s.source_id: s for s in group}
            utc_map = {s.source_id: parse_utc(s.date) for s in group}
            superseded_ids: set[str] = set()

            for newer in group:
                target_id = newer.supersedes.strip() if newer.supersedes else ""
                if not target_id or target_id == newer.source_id:
                    continue
                if target_id not in by_id:
                    continue
                dt_new = utc_map[newer.source_id]
                dt_old = utc_map[target_id]
                if dt_new is not None and dt_old is not None and dt_new > dt_old:
                    superseded_ids.add(target_id)

            active = [s for s in group if s.source_id not in superseded_ids]
            if not active:
                out[key] = ConflictResolution(
                    conflict_key=key,
                    status="empty",
                    superseded_ids=tuple(sorted(superseded_ids)),
                    reason="ERR_NO_ACTIVE_SOURCE",
                )
                continue

            distinct_texts = {normalize_text(s.text) for s in active}
            if len(distinct_texts) == 1:
                winner = max(
                    active,
                    key=lambda s: utc_map[s.source_id]
                    or datetime.min.replace(tzinfo=timezone.utc),
                )
                out[key] = ConflictResolution(
                    conflict_key=key,
                    status="resolved",
                    active_sources=tuple(active),
                    superseded_ids=tuple(sorted(superseded_ids)),
                    winner=winner,
                    reason="OK_SUPERSEDED" if superseded_ids else "OK_CONSISTENT",
                )
            else:
                out[key] = ConflictResolution(
                    conflict_key=key,
                    status="contradicted",
                    active_sources=tuple(active),
                    superseded_ids=tuple(sorted(superseded_ids)),
                    winner=None,
                    reason="ERR_UNRESOLVED_CONFLICT",
                )
        return out
