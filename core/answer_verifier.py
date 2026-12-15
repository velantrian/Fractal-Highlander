"""Minimal deterministic verifier for adaptive answers (AS, 2026-12-15).

No model, no vibes: the only claims this verifier can confirm are exact
ones — numbers, ISO dates and quoted spans in the fast answer — and only
when every such claim appears verbatim (normalised) in evidence text the
caller supplies, e.g. the recalled memory context the answer was built
from. No evidence, no exact claims, or one unsupported claim all raise,
which ``verify_in_background`` records as UNKNOWN — never confirmed.
Unsupported is not the same as false, so this verifier never REJECTS or
CORRECTS; it confirms exact support or honestly abstains.

Compound exact claims stay whole (2026-12-15 hardening): a sign, percent,
fraction, range, time or dotted date is part of the claim, so "-5" is not
supported by "5", "1/2" / "12:30" / "10-20" are not supported by their
components scattered in the evidence, and "12" is not supported by "12%".
Splitting them confirmed answers the evidence never stated.

A bare number coinciding with an unrelated number in the evidence is
not support (2026-12-15 hardening): a numeric claim confirms only when
content words in its answer clause (``450 ответов``) also
appear, stem-matched, in the evidence clause stating the number
(two matches when the answer clause offers two anchor words). Every
occurrence in the answer must anchor, so one supported ``450`` cannot
carry a second, invented ``450``. A claim with no neighbouring content
word abstains. Residual limit: same-topic coincidence (the anchor word
near an unrelated same number) can still confirm; snippets are returned
so a human can see exactly what matched, and semantic verification
remains a later layer. Quoted spans stay verbatim-only: the quote
itself is the context.

The qualifier around a claim is part of the claim (2026-12-15
hardening): "не 450", "планируется 450", "возможно 450", "больше 450",
"до 450", "450 тысяч" and "раньше было 450" do not state the same fact
as a bare "450", in either direction, and a question states nothing.
The sentence carrying the number in the answer and the sentence
carrying it in the evidence must carry the same qualifier signature,
else abstain. A capitalised name in the answer (``Берлине``, ``Кариф``)
must also appear in the evidence: one true number must not carry an
invented city or person beside it into CONFIRMED.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable

from core.adaptive_answer import AnswerEnvelope, AnswerStatus

_MAX_CLAIMS = 50
_SNIPPET_CHARS = 300

_QUOTED = re.compile(
    r"«([^»]{2,200})»|\"([^\"]{2,200})\"|“([^”]{2,200})”|„([^“]{2,200})“")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
# A textual date is one exact claim, in the order stated: extracting
# its numbers separately let "2026 декабря 1" confirm on evidence
# stating "1 декабря 2026", because each number anchored on the month
# word independently (Duet stress residual). The swapped order is
# extracted too, as its own phrase, so it must appear as stated.
_MONTH_WORDS = (
    "января|февраля|марта|апреля|мая|июня|июля|августа|сентября|"
    "октября|ноября|декабря|январь|февраль|март|апрель|май|июнь|"
    "июль|август|сентябрь|октябрь|ноябрь|декабрь|january|february|"
    "march|april|may|june|july|august|september|october|november|"
    "december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")
_TEXTUAL_DATES = (
    re.compile(rf"(?<!\w)\d{{1,2}}\s+(?:{_MONTH_WORDS})\s+\d{{4}}(?!\w)",
               re.IGNORECASE),
    re.compile(rf"(?<!\w)\d{{4}}\s+(?:{_MONTH_WORDS})\s+\d{{1,2}}(?!\w)",
               re.IGNORECASE),
    re.compile(rf"(?<!\w)(?:{_MONTH_WORDS})\s+\d{{1,2}},?\s+\d{{4}}(?!\w)",
               re.IGNORECASE),
    re.compile(rf"(?<!\w)\d{{1,2}}\s+(?:{_MONTH_WORDS})(?!\w)",
               re.IGNORECASE),
    re.compile(rf"(?<!\w)(?:{_MONTH_WORDS})\s+\d{{1,2}}(?!\w)",
               re.IGNORECASE),
    re.compile(rf"(?<!\w)(?:{_MONTH_WORDS})\s+\d{{4}}(?!\w)",
               re.IGNORECASE),
    re.compile(rf"(?<!\w)\d{{4}}\s+(?:{_MONTH_WORDS})(?!\w)",
               re.IGNORECASE),
)
_IDENTIFIERS = (
    # Hyphenated IDs stay whole: "B-17" is not the number 17, and
    # evidence about B-71 must not support it (BI, 2026-12-15).
    # Multi-segment IDs stay whole too: "ZX-41-B" truncated to "ZX-41"
    # let a ZX-41-C ticket confirm on ZX-41-B evidence (BJ/BM,
    # 2026-12-15). Trailing segments are uppercase/digit (or a short
    # lowercase tag) so "B-17-готов" does not swallow the next word.
    re.compile(r"(?<![\w-])[A-Za-zА-ЯЁа-яё]{1,8}-\d+"
               r"(?:-[A-ZА-ЯЁ0-9]{1,8}|-[a-zа-яё]{1,2}(?![\w]))*"
               r"(?![\w])"),                                              # B-17, ZX-41-B
    # Dotted/slash IDs stay whole too: "A.B.C.D" / "A/B/C" extracted
    # no claim at all, so a neighbouring true number confirmed an
    # invented ID (BO, 2026-12-15). Segments are short and uppercase
    # so ordinary prose ("и/или", "e.g. далее") is not an ID.
    re.compile(r"(?<![\w.])[A-ZА-ЯЁ]{1,4}(?:\.[A-ZА-ЯЁ0-9]{1,4}){2,}"
               r"(?![\w])(?!\.[A-ZА-ЯЁ0-9])"),                           # A.B.C.D
    re.compile(r"(?<![\w/])[A-ZА-ЯЁ]{1,4}(?:/[A-ZА-ЯЁ0-9]{1,4}){2,}"
               r"(?![\w/])"),                                            # A/B/C
)
# Compound claims, most specific first; matched spans are masked so their
# components are never re-extracted as separate, weaker claims.
_COMPOUND = (
    re.compile(r"(?<![\w.,])\d{1,2}\.\d{1,2}\.\d{2,4}(?![\w])(?!\.\d)"),  # 15.12.2026
    re.compile(r"(?<![\w.,:])\d{1,2}:\d{2}(?::\d{2})?(?![\w:])"),          # 12:30[:45]
    *_IDENTIFIERS,
    # A range keeps its whole span whatever dash joins it: "10 — 20"
    # split into bare 10 and 20, which "10-20" evidence states as
    # neither, so even the same range abstained (Codex, 2026-12-15).
    re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?[^\S\r\n]*[-–—][^\S\r\n]*"
               r"\d+(?:[.,]\d+)?(?![\w])"),                              # 10-20
    re.compile(r"(?<![\w.,/])\d+/\d+(?![\w/])"),                           # 1/2
    # Versions/IPs stay whole: "2.5.1" truncated to "2.5" abstained
    # even on verbatim evidence (BO, 2026-12-15).
    re.compile(r"(?<![\w.,])\d+(?:\.\d+){2,}(?![\w])(?!\.\d)"),        # 2.5.1
    # A number glued to a word suffix is an ordinal/adjective, not the
    # bare count: "5-летний" is not supported by "на 5 лет", "3-е
    # место" not by "3 места" (Claude Duet, 2026-12-15).
    re.compile(r"(?<![\w.,])\d+-[A-Za-zА-ЯЁа-яё]{1,12}(?![\w-])"),        # 5-летний
)
# Sign is part of the claim when attached to the digits ("-5", "−5", "+5");
# a spaced minus is subtraction punctuation, not a sign.
_NUMBER = re.compile(r"(?<![\w.,])[-−+]?\d+(?:[.,]\d+)?\s?%?(?![\w])")
_ENUMERATION = re.compile(r"^\s*\d+[.)]\s")
_NUMERIC_CLAIM = re.compile(
    r"^[-+]\d[\d.,:/%-]*$|^\d[\d.,:/%-]*$"
    r"|^[a-zа-яё]{1,8}-\d+(?:-[a-zа-яё0-9]{1,8})*$"
    r"|^[a-zа-яё]{1,4}(?:[./][a-zа-яё0-9]{1,4}){2,}$"
    r"|^\d+-[a-zа-яё]{1,12}$")
# Word-or-number tokens of normalised text, for anchor windows.
_TOKEN = re.compile(
    r"[a-zа-яё]{1,8}-\d+(?:-[a-zа-яё0-9]{1,8})*(?![\w])"
    r"|[a-zа-яё]{1,4}(?:[./][a-zа-яё0-9]{1,4}){2,}(?![\w])|[a-zа-яё]+"
    r"|(?<![\w.,:/+\-])\d+-[a-zа-яё]{1,12}(?![\w-])"
    r"|[$€£¥₽₴₸]"
    r"|(?<![\w.,:/+\-])[-+]?\d[\d.,:/-]*\d%?(?![\w%])"
    r"|(?<![\w.,:/+\-])[-+]?\d%?(?![\w%])")
_WORD = re.compile(r"^[a-zа-яё]+$")
_IDENTIFIER = re.compile(r"(?<![\w])[A-Za-z_][A-Za-z0-9_]*(?![\w])")
_ASSIGNED = re.compile(r"(?<![\w])([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*[-+]?\d")
_ID_TOKEN = re.compile(r"[a-zа-яё]{1,8}-\d+(?:-[a-zа-яё0-9]{1,8})*$")
# A unit or currency next to a number is part of the claim: "12 кг" is
# not "12 г", "$12" is not "€12", "12 мс" is not "12 с". Short units
# (one/two letters, "г", "с" are even grammar letters) were invisible
# to the anchor check and confirmed the wrong quantity (Claude Duet,
# 2026-12-15). Longer unit words ("минут", "рублей") stay anchors.
_CURRENCY = frozenset("$€£¥₽₴₸")
_UNITS = frozenset(
    "км м см мм нм кг г мг мкг т л мл с сек мс мкс нс мин ч д дн нед мес "
    "гб мб кб тб пб бит байт гц кгц мгц ггц вт квт мвт втч квтч в ма а "
    "руб р коп грн тг млн млрд трлн шт "
    "km m cm mm nm kg g mg t l ml s sec ms us ns min h hr d wk mo yr "
    "gb mb kb tb pb b hz khz mhz ghz w kw mw kwh v ma usd eur rub "
    "pcs bn mn k".split())
# Full-word units/currencies canonicalised (Duet stress corpus):
# "12 недель" is not "12 месяцев", "500 долларов" is not "500 евро",
# while "12 дней" and "12 days" agree.
_UNIT_GROUPS = {
    "day": "д дн день дня дней сутки суток d day days",
    "week": "нед неделя недели недель неделю wk week weeks",
    "month": "мес месяц месяца месяцев mo month months",
    "year": "год года лет yr year years",
    "hour": "ч час часа часов h hr hour hours",
    "minute": "мин минута минуты минут min minute minutes",
    "second": "с сек секунда секунды секунд s sec second seconds",
    "degree": "градус градуса градусов degree degrees",
    "person": "человек чел person persons people",
    "rub": "₽ руб р рубль рубля рублей rub rubles roubles",
    "usd": "$ доллар доллара долларов usd dollar dollars",
    "eur": "€ евро eur euro euros",
    "gbp": "£ фунт фунта фунтов gbp pound pounds",
    "km": "км километр километра километров km kilometer kilometers kilometre kilometres",
    "m": "м метр метра метров m meter meters metre metres",
    "kg": "кг килограмм килограмма килограммов kg kilogram kilograms",
    "g": "г грамм грамма граммов g gram grams",
    "t": "т тонна тонны тонн t ton tons tonne tonnes",
    "mile": "миля мили миль mile miles",
    "foot": "фут фута футов foot feet",
    "gb": "гб gb", "mb": "мб mb", "tb": "тб tb", "kb": "кб kb",
}
_UNIT_CANON = {word: canon for canon, words in _UNIT_GROUPS.items()
               for word in words.split()}
# Generic neighbours anchor nothing: "всего 12" in any evidence would
# otherwise carry any "всего 12 ответов" answer.
_STOPWORDS = frozenset(
    "всего итого примерно около почти ровно точно также тоже это что как "
    "для при или уже ещё еще был была были есть нет вот так там тут "
    "когда после перед более менее очень можно нужно будет была быть сейчас "
    "теперь сегодня завтра вчера "
    "total about around exactly also this that with from there then than "
    "the a an currently now today tomorrow yesterday "
    "more less very just".split())
_NEGATIONS = frozenset("не нет нету нельзя никогда ни not never no".split())
# Qualifier words flip or soften the stated fact; see _qualifiers.
_HYPOTHETICAL = frozenset("если бы if would".split())
_PLAN_WORDS = frozenset("будет будут plan planned planning will".split())
_PLAN_PREFIXES = ("планиру", "запланир", "намерен", "предсто", "ожида")
_POSSIBLE_WORDS = frozenset(
    "наверное кажется может maybe perhaps possibly probably might".split())
_POSSIBLE_PREFIXES = ("возможн", "вероятн")
_OUTDATED = frozenset("раньше ранее прежде formerly previously".split())
_QUALIFIER_WORDS = {
    **{word: "neg" for word in _NEGATIONS},
    **{word: "hypothetical" for word in _HYPOTHETICAL},
    **{word: "plan" for word in _PLAN_WORDS},
    **{word: "possible" for word in _POSSIBLE_WORDS},
    **{word: "outdated" for word in _OUTDATED},
}
_OUTDATED_PREFIXES = ("устарел", "отмен", "superseded", "obsolete", "outdated",
                      "removed", "deprecated", "legacy")
# Denial/rumour negates a reported claim (Duet stress corpus).
_DENIAL_PREFIXES = ("опроверг", "отрица", "неправд", "неверн", "слух",
                    "ложь", "ложн", "denied", "denies", "deny", "rumo",
                    "untrue", "false")
# Bounds keep their direction: "больше 450" is not "меньше 450".
_BOUNDS = {
    "больше": "gt", "более": "gt", "свыше": "gt", "more": "gt", "over": "gt",
    "меньше": "lt", "менее": "lt", "less": "lt", "under": "lt",
    "около": "approx", "примерно": "approx", "почти": "approx",
    "about": "approx", "around": "approx", "nearly": "approx",
    "минимум": "min", "максимум": "max",
}
_SCALES = (("тыс", "scale_k"), ("миллион", "scale_m"),
           ("миллиард", "scale_b"), ("thousand", "scale_k"),
           ("million", "scale_m"), ("billion", "scale_b"))
# Sentence ends, keeping the delimiter so a question stays a question.
# Dots between digits (3.14, 15.12.2026) are part of the number.
# A dot between word characters is inside a token ("A.B.C.D", "2.5.1",
# "3.14"), not a sentence end; "Dr. Mira" still splits (dot + space).
_SENTENCE_SPLIT = re.compile(
    r"((?<!\w)\.+|\.+(?!\w)|[!?…\n]+)")
# Only a capital initial marks a name: a lowercase English word
# ("the warehouse holds 12 bolts") is prose, not a proper name to
# check against the evidence (Codex, 2026-12-15).
_CAPITALISED = re.compile(
    r"(?<!\w)[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё]+"
    r"(?:-[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё]+)*(?!\w)")
# Contrastive modifiers distinguish one entity from another: "первого
# автора 450" is not supported by "второго автора 450" even though the
# topic anchors match (BE, 2026-12-15). Every such word in the answer
# clause must stem-match the evidence clause stating the number.
_CONTRASTIVE_PREFIXES = (
    "перв", "втор", "трет", "четвёрт", "четверт", "пяты", "пятог",
    "пятой", "пятую", "пятых", "шесты", "шестог", "шестой", "шестую",
    "шестых", "седьм", "восьм", "девят", "десяты", "десятог",
    "десятой", "десятую", "десятых", "последн", "друг", "иног",
    "иной", "прежн", "новы", "новог", "новой", "новую", "новых",
    "стары", "старш", "старого", "старой", "старую", "старых",
    "младш", "левы", "левог", "левом", "левой", "левую", "правы",
    "правог", "правом", "правой", "правую", "верхн",
    "нижн", "внутренн", "внешн", "главн", "следующ", "предыдущ",
    "текущ", "бывш", "first", "second", "third", "last", "other",
    "previous", "next", "former", "current")
# Common sentence starters are not names; anything else capitalised at
# sentence start is checked against the evidence like a mid-sentence
# name, so "Берлин — город, в каноне 450" cannot ride on Hamburg
# evidence (BF, 2026-12-15). A false abstention is honest UNKNOWN.
_SENTENCE_STARTERS = frozenset(
    "сегодня завтра вчера сейчас теперь потом затем сначала далее наконец "
    "раньше ранее прежде всего итого примерно около почти ровно точно "
    "да нет он она они мы вы ты его её их мой твой наш ваш свой "
    "однако поэтому например кстати вообще конечно вероятно возможно "
    "наверное вот это эта этот эти такой такая каждый любая любой "
    "все всё оба обе сам сама если когда пока чтобы хотя тоже также "
    "уже ещё еще только даже ведь именно просто total today tomorrow "
    "yesterday now then however therefore example the this that "
    "there here".split())
_ANCHOR_WINDOW = 6  # tokens either side of the evidence number
# Symmetric with the evidence window: an attribute can precede the
# entity, copula and currency ("the price of Mongolia II is $18742"),
# and a 4-token answer window dropped "price" while keeping the name,
# so budget evidence confirmed a price claim (Duet stress residual).
_ANSWER_WINDOW = 6  # tokens either side of the answer number
# Clause boundaries: an anchor in the next clause ("Влажность 12%,
# скидка неизвестна") states a different fact. Dots/commas between
# digits (3.14, 15.12.2026) are part of the number, not boundaries.
# An em dash is NOT a boundary: "Ответов — 450" and "во второй — 7"
# put the number at the end of its clause, and splitting on the dash
# isolated it from every anchor, so even verbatim evidence abstained
# (BJ/BM, 2026-12-15). Semicolons/commas still separate facts.
_CLAUSE_SPLIT = re.compile(
    r"(?<!\w)\.|\.(?!\w)|[!?;,\n]+"
    r"|\s+(?:и|а|но|and|or|but)\s+")
# Single letters that are grammar, not entities: "в 2025 году" states
# no project В. Any other lone letter in a number's clause ("проекта
# B — 12") names the entity and must appear in the evidence clause.
_SINGLE_LETTER_GRAMMAR = frozenset("вскуоаяг") | frozenset("ai")


def _as_text(value: str | None, name: str) -> str:
    """Text boundary: None is empty, anything non-str abstains.

    A dirty caller type (int/list/bytes/bool) used to crash with
    AttributeError/TypeError instead of the documented ValueError
    abstention, so a direct caller could fall where the background
    runner would have recorded UNKNOWN (2026-12-15).
    """
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text, got {type(value).__name__}")
    return value


def _normalise(text: str) -> str:
    text = _as_text(text, "text").lower().replace("\u00a0", " ").replace("−", "-")
    text = re.sub(r"(?<=\d)[\s](?=\d{3}\b)", "", text)  # 1 000 -> 1000
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)  # 3,14 -> 3.14
    text = re.sub(r"(?<=\d)\s+%", "%", text)  # 12 % -> 12%
    # Spaced em dash after an identifier separates ("srv-10 — 10512"):
    # joining it would forge the range "10-10512". After a standalone
    # number it is a range ("10 — 20" = "10-20", delivery contract).
    text = re.sub(r"(?<=\d)\s*[-–]\s*(?=\d)|(?<=\d)—(?=\d)", "-", text)
    text = re.sub(r"(?<![\w-])(\d+)\s+—\s+(?=\d)", r"\1-", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_claims(answer_text: str) -> tuple[str, ...]:
    """Exact claims worth checking: quotes, dates, compound and plain numbers.

    List markers (``1.`` / ``2)`` at line start) are formatting, not
    claims, and are stripped before number extraction.
    """
    text = "\n".join(
        _ENUMERATION.sub("", line)
        for line in _as_text(answer_text, "answer_text").splitlines()
    )
    # Space-grouped thousands are one number in claims too.
    text = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}\b)", "", text)
    claims: list[str] = []
    for match in _QUOTED.finditer(text):
        claims.append(next(group for group in match.groups() if group))
    claims.extend(_DATE.findall(text))
    masked = _DATE.sub(" ", text)
    for pattern in _TEXTUAL_DATES:
        claims.extend(re.sub(r"\s+", " ", m.group(0)).strip()
                      for m in pattern.finditer(masked))
        masked = pattern.sub(" ", masked)
    for pattern in _COMPOUND:
        claims.extend(m.group(0).strip() for m in pattern.finditer(masked))
        masked = pattern.sub(" ", masked)
    claims.extend(m.group(0).strip() for m in _NUMBER.finditer(masked))
    seen: dict[str, str] = {}
    for claim in claims:
        seen.setdefault(_normalise(claim), claim.strip())
    return tuple(seen.values())


def _content_word(token: str) -> bool:
    return bool(_WORD.match(token)) and len(token) >= 3 \
        and token not in _STOPWORDS


def _stem_match(word: str, other: str) -> bool:
    """Loose Russian/English stem match: каноне~канон, ответов~ответы.

    Deliberately conservative — a missed match only abstains (UNKNOWN),
    while a loose one could anchor a coincidence. ``граница`` does not
    match ``гранат`` (common prefix 4), ``старт`` does not match
    ``стартовал`` (length gap 4).
    """
    if word == other:
        return True
    short, long = sorted((word, other), key=len)
    if long.startswith(short) and len(long) - len(short) <= 3:
        return True
    common = 0
    for a, b in zip(word, other):
        if a != b:
            break
        common += 1
    return common >= 5 and common >= len(short) - 2


_NAME_ENDINGS = ("ою", "ею", "ой", "ей", "ом", "ем", "ах", "ях", "ам", "ям",
                 "а", "я", "у", "ю", "е", "ы", "и", "ь", "й", "s")


def _name_stem(word: str) -> str:
    for ending in _NAME_ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[:-len(ending)]
    return word


def _name_match(name: str, token: str) -> bool:
    """A name matches only itself or its case forms.

    _stem_match merged different entities (Сокол/Соколов, Ким/Кимова,
    Fix/Fixler) in the Duet stress corpus; only inflection endings
    may differ for proper names.
    """
    if name == token:
        return True
    a, b = _name_stem(name), _name_stem(token)
    return a == b or a == token or name == b


def _clauses(normalised_text: str) -> list[list[str]]:
    """Tokenised clauses; anchors never cross a clause boundary."""
    return [tokens for part in _CLAUSE_SPLIT.split(normalised_text)
            if (tokens := _TOKEN.findall(part))]


def _unit(tokens: list[str] | None, index: int | None) -> frozenset[str]:
    """Unit/currency marks directly around tokens[index] in its clause."""
    if not tokens or index is None:
        return frozenset()
    marks: set[str] = set()
    if index >= 1 and tokens[index - 1] in _CURRENCY:
        marks.add(_UNIT_CANON.get(tokens[index - 1], tokens[index - 1]))
    if index + 1 < len(tokens):
        following = tokens[index + 1]
        pair = tuple(tokens[index + 1:index + 3])
        if pair in (("a", "m"), ("p", "m")):
            marks.add(pair[0] + "m")
        elif following in ("am", "pm"):
            marks.add(following)
        elif following in _CURRENCY or following in _UNITS \
                or following in _UNIT_CANON:
            marks.add(_UNIT_CANON.get(following, following))
            # Compound units: "1504 м/с" is not "1504 м" (stress corpus).
            if index + 2 < len(tokens) and (following, tokens[index + 2]) in (
                    ("м", "с"), ("км", "ч"), ("m", "s"), ("km", "h")):
                marks.add(following + "/" + tokens[index + 2])
    return frozenset(marks)


def _anchors(tokens: list[str], index: int, window: int) -> tuple[str, ...]:
    """Distinct content words near tokens[index] within its clause."""
    tokens, index = _local_view(tokens, index, window)
    found: dict[str, None] = {}
    for pos in range(max(0, index - window),
                     min(len(tokens), index + window + 1)):
        if pos != index and _content_word(tokens[pos]):
            found.setdefault(tokens[pos])
    return tuple(found)


def _sentences(normalised_text: str) -> list[tuple[str, bool]]:
    """(sentence, is_question) pairs; a question states no fact."""
    parts = _SENTENCE_SPLIT.split(normalised_text)
    sentences = []
    for i in range(0, len(parts), 2):
        text = parts[i]
        delimiter = parts[i + 1] if i + 1 < len(parts) else ""
        if text.strip():
            sentences.append((text, "?" in delimiter))
    return sentences


_CONTRAST_NOW = re.compile(r"\b(теперь|сейчас|now|currently)\b")


def _intro_labels(normalised_line: str) -> frozenset[str]:
    """Qualifier labels of an introductory clause opening a line.

    "Раньше было так: …", "Планируется: …", "Неверно, что …" qualify
    the whole introduced line, including later sentence fragments
    split by periods inside code/table cells. Sentence-wide labels
    alone lost the prefix once a fragment boundary intervened, so a
    current-state line confirmed an "earlier it was" answer (Duet
    stress residual). Only a short head before the first colon/comma
    counts as an introduction.
    """
    separators = [(normalised_line.find(sep), sep)
                  for sep in (":", ",") if sep in normalised_line]
    if not separators:
        return frozenset()
    position, _sep = min(separators)
    head_tokens = _TOKEN.findall(normalised_line[:position])
    if not head_tokens or len(head_tokens) > 8:
        return frozenset()
    return _sentence_labels(head_tokens)


def _line_intro_labels(normalised_lines: list[str]) -> list[frozenset[str]]:
    """Intro labels per line; an intro-only line scopes the next line."""
    result: list[frozenset[str]] = []
    carry: frozenset[str] = frozenset()
    for line in normalised_lines:
        if not line.strip():
            carry = frozenset()
            result.append(frozenset())
            continue
        intro = _intro_labels(line)
        result.append(intro | carry)
        if line.rstrip().endswith(":") and intro \
                and len(_TOKEN.findall(line)) <= 8:
            carry = intro
        else:
            carry = frozenset()
    return result


def _line_segments(normalised_line: str,
                   prefix_labels: frozenset[str],
                   ) -> list[tuple[str, frozenset[str]]]:
    """Split a line at a present-tense contrast ("…; теперь …").

    The introductory qualifier scopes only up to the contrast; what
    follows states the current fact and must not inherit "earlier".
    A marker followed by its own qualifier ("…, сейчас устарело") is
    not a clean present contrast: the outdated label belongs to the
    claim before it, so the line is not split there.
    """
    segments: list[tuple[str, frozenset[str]]] = []
    start = 0
    labels = prefix_labels
    for match in _CONTRAST_NOW.finditer(normalised_line):
        following_labels = _sentence_labels(
            _TOKEN.findall(normalised_line[match.end():]))
        if following_labels & {"outdated", "plan", "neg", "possible",
                               "hypothetical"}:
            continue
        segments.append((normalised_line[start:match.start()], labels))
        start = match.start()
        labels = frozenset()
    segments.append((normalised_line[start:], labels))
    return segments


def _sentences_with_intro(
        normalised_line: str,
        prefix_labels: frozenset[str]) -> list[tuple[str, bool, frozenset]]:
    labels = prefix_labels or _intro_labels(normalised_line)
    return [(sentence, question, segment_labels)
            for segment, segment_labels
            in _line_segments(normalised_line, labels)
            for sentence, question in _sentences(segment)]


_ENUMERATION_LINE = re.compile(r"^\s*(\d+)[.)]\s+(.*)$")


def _check_enumeration_identity(answer_text: str,
                                evidence_lines: list[str]) -> None:
    """A reproduced numbered heading keeps its number.

    A list marker in the answer's own formatting is not a claim, but
    when the evidence states the same heading line under a different
    number, the number is part of that line's identity: "10. Поиск
    «сиротских» эпизодов" is not supported by "5. Поиск …" merely
    because the quoted word matches (Duet stress residual). Evidence
    stating the same text without a marker stays acceptable.
    """
    answer_numbered = []
    for line in answer_text.splitlines():
        match = _ENUMERATION_LINE.match(line)
        if match:
            tokens = _TOKEN.findall(_normalise(match.group(2)))
            if len(tokens) >= 2:
                answer_numbered.append((match.group(1), tokens))
    if not answer_numbered:
        return
    evidence_numbered = []
    for line in evidence_lines:
        match = _ENUMERATION_LINE.match(line)
        if match:
            evidence_numbered.append(
                (match.group(1),
                 _TOKEN.findall(_normalise(match.group(2)))))
    for answer_number, answer_tokens in answer_numbered:
        for number, evidence_tokens in evidence_numbered:
            if number == answer_number or len(evidence_tokens) < 2:
                continue
            common = 0
            for a, b in zip(answer_tokens, evidence_tokens):
                if a != b:
                    break
                common += 1
            if common >= 2 and common == min(len(answer_tokens),
                                              len(evidence_tokens)):
                raise ValueError(
                    f"unsupported exact claim: {answer_number!r} "
                    "(list number present but its context does not match)")


def _qualifiers(tokens: list[str], index: int) -> frozenset[str]:
    """Qualifier signature of the sentence stating tokens[index].

    Negation, hypothesis, plan, possibility and outdated markers count
    sentence-wide ("возможно, в каноне 450" — the comma splits the
    clause, not the fact). Bounds count near the number, scale only
    directly after it ("450 тысяч"), "до"/"от" only directly before
    it, so "до встречи в 12:30" stays a plain time.
    """
    labels: set[str] = set(_sentence_labels(tokens))
    view, index = _local_view(tokens, index, 3)
    near = view[max(0, index - 3):index] + view[index + 1:index + 3]
    return _near_labels(view, index, labels, near)


def _local_view(tokens: list[str], index: int,
                window: int) -> tuple[list[str], int]:
    """Tokens around tokens[index] with currency marks dropped.

    Currency tokens carry the unit check (``_unit``), not words: counted
    as positions they pushed "до" / "около" / anchors out of their
    windows ("до $450" lost its up-to bound). Only a local slice is
    rebuilt, so the cost stays O(window) per call.
    """
    lo = max(0, index - window - 8)
    hi = min(len(tokens), index + window + 9)
    view: list[str] = []
    new_index = 0
    for pos in range(lo, hi):
        if pos == index:
            new_index = len(view)
            view.append(tokens[pos])
        elif tokens[pos] not in _CURRENCY:
            view.append(tokens[pos])
    return view, new_index


_SENTENCE_LABEL_CACHE: dict[int, tuple[list[str], frozenset[str]]] = {}


def _sentence_labels(tokens: list[str]) -> frozenset[str]:
    """Sentence-wide qualifier labels (negation, plan, outdated, ...).

    Memoised per token list object within one verification: computing
    them once per candidate occurrence made a long evidence sentence
    with many equal numbers quadratic (4000 x "1" = 5.9 s, 20000 =
    35.7 s of blocked event loop; Claude Duet, 2026-12-15).
    """
    cached = _SENTENCE_LABEL_CACHE.get(id(tokens))
    if cached is not None and cached[0] is tokens:
        return cached[1]
    labels: set[str] = set()
    for token in tokens:
        label = _QUALIFIER_WORDS.get(token)
        if label is not None:
            labels.add(label)
        # Prefix forms (планируется, возможно, ожидается, устарело…)
        # all start with one of these letters; other tokens skip the
        # startswith checks entirely.
        elif token[0] in "пзновуsoлdrufl":
            if token.startswith(_DENIAL_PREFIXES):
                labels.add("neg")
            elif token.startswith(_PLAN_PREFIXES):
                labels.add("plan")
            elif token.startswith(_POSSIBLE_PREFIXES):
                labels.add("possible")
            elif token.startswith(_OUTDATED_PREFIXES):
                labels.add("outdated")
    result = frozenset(labels)
    if len(_SENTENCE_LABEL_CACHE) > 4096:
        _SENTENCE_LABEL_CACHE.clear()
    _SENTENCE_LABEL_CACHE[id(tokens)] = (tokens, result)
    return result


def _near_labels(tokens: list[str], index: int, labels: set[str],
                 near: list[str]) -> frozenset[str]:
    for token in near:
        if token in _BOUNDS:
            labels.add(_BOUNDS[token])
        elif token.startswith(("минимальн", "максимальн")):
            labels.add("min" if token.startswith("минимальн") else "max")
    before = tokens[index - 1] if index >= 1 else ""
    if before == "до":
        labels.add("up_to")
    elif before == "от":
        labels.add("from")
    pair = tuple(tokens[max(0, index - 2):index])
    if pair == ("up", "to"):
        labels.add("up_to")
    elif pair == ("at", "least"):
        labels.add("min")
    elif pair == ("at", "most"):
        labels.add("max")
    if index + 1 < len(tokens):
        following = tokens[index + 1]
        for prefix, label in _SCALES:
            if following.startswith(prefix):
                labels.add(label)
                break
    return frozenset(labels)


def _occurrences(normalised_text: str, raw: str = "",
                 prefix_labels: frozenset[str] = frozenset()) -> list[tuple]:
    """Every token occurrence with its clause and sentence context.

    Returns (token, clause, clause_index, sentence_tokens,
    sentence_index, is_question, raw, prefix_labels), where
    prefix_labels are the introductory-qualifier labels scoping the
    line (see _intro_labels). Clause tokens are a subsequence of the
    sentence tokens (conjunctions drop out), so a walking pointer
    maps each clause token back to its sentence position.
    """
    found = []
    labels = prefix_labels or _intro_labels(normalised_text)
    for segment, segment_labels in _line_segments(normalised_text, labels):
        for sentence, is_question in _sentences(segment):
            sentence_tokens = _TOKEN.findall(sentence)
            pointer = 0
            for clause in _clauses(sentence):
                for clause_index, token in enumerate(clause):
                    while pointer < len(sentence_tokens) \
                            and sentence_tokens[pointer] != token:
                        pointer += 1
                    sentence_index = min(pointer, len(sentence_tokens) - 1)
                    pointer += 1
                    found.append((token, clause, clause_index,
                                  sentence_tokens, sentence_index,
                                  is_question, raw, segment_labels))
    return found


def _proper_nouns(answer_text: str) -> tuple[str, ...]:
    """Capitalised names in the answer, sentence-initial ones included.

    A capital mid-sentence is a name, and an invented one beside a
    true number must not ride into CONFIRMED. A sentence-initial
    capital is ambiguous, but skipping it let "Берлин — город, в
    каноне 450 ответов" confirm on Hamburg evidence (BF,
    2026-12-15), so initial words are checked too, apart from common
    sentence starters; a miss abstains honestly as UNKNOWN.
    """
    # Segments of an ID ("AB.CD.EF", "AB/CD/EF", "AB-12-CD") are ID
    # parts, not names; the ID claim itself is checked whole, so mask
    # identifiers out (positions preserved) before looking for names.
    # Unmasked, "ab"/"cd"/"ef" were checked as names against evidence
    # tokens that keep the ID whole, and verbatim evidence abstained
    # (Codex, 2026-12-15).
    prose = _as_text(answer_text, "answer_text")
    for pattern in _IDENTIFIERS:
        prose = pattern.sub(lambda match: " " * len(match.group()), prose)
    names: dict[str, None] = {}
    for match in _CAPITALISED.finditer(prose):
        before = (prose[:match.start()]).rstrip()
        initial = not before or before[-1] in ".!?…\n"
        for part in match.group(0).split("-"):
            lowered = part.lower()
            if initial and lowered in _SENTENCE_STARTERS:
                continue
            names.setdefault(lowered)
    return tuple(names)


def _quote_snippets(
    claim: str,
    answer_sentences: list[tuple[str, bool, frozenset]],
    evidence_sentences: list[tuple[str, bool, str, frozenset]],
    names: tuple[str, ...],
) -> list[str]:
    """Return matching evidence lines for each occurrence of a quote.

    The words around the quote are part of the claim (Codex,
    2026-12-15): a name stated beside the quote in the answer
    ("Mira wrote …") must be stated beside it in the evidence
    sentence too — Nora's or Miran's identical quote, with Mira
    mentioned in another sentence, is not Mira's. Name matching here
    is exact, not stemmed: "mira" stem-matches "miran". The
    qualifier signature is read from the context outside the quote,
    so a negation inside the quoted words ("do not ship") neither
    supports nor blocks, while "Mira did not write …" does not
    support the plain attribution. The snippet is the line that
    actually matched, not the first line containing the quote.
    """
    literal = re.compile(r"(?<!\w)" + re.escape(_normalise(claim)) + r"(?!\w)")
    candidates = []
    for sentence, question, raw, prefix_labels in evidence_sentences:
        if not question and literal.search(sentence):
            context = _TOKEN.findall(literal.sub(" ", sentence))
            candidates.append((set(context),
                               _sentence_labels(context) | prefix_labels,
                               raw))

    snippets = []
    for sentence, question, prefix_labels in answer_sentences:
        if not literal.search(sentence):
            continue
        context = _TOKEN.findall(literal.sub(" ", sentence))
        qualifiers = _sentence_labels(context) | prefix_labels
        speakers = set(names).intersection(context)
        snippet = next(
            (raw for words, labels, raw in candidates
             if labels == qualifiers and speakers.issubset(words)),
            None,
        )
        if question or snippet is None:
            raise ValueError(
                f"unsupported exact claim: {claim!r} "
                "(quote present but its context does not match)")
        entry = f"{claim} ← {snippet[:_SNIPPET_CHARS]}"
        if entry not in snippets:
            snippets.append(entry)
    if not snippets:
        raise ValueError(
            f"unsupported exact claim: {claim!r} "
            "(no complete quote context)")
    return snippets


_ROMAN_SUFFIX = frozenset({"ii", "iii", "iv", "vi", "vii", "viii", "ix"})


def _name_suffixes(tokens, names) -> frozenset:
    """Letter/roman tokens directly following a name.

    Tokenisation splits "Альфа-Б" into "альфа", "б"; recovering the
    suffix keeps Альфа and Альфа-Б / Mongolia and Mongolia II apart.
    """
    found = set()
    if not tokens or not names:
        return frozenset()
    for pos in range(len(tokens) - 1):
        nxt = tokens[pos + 1]
        is_letter = (len(nxt) == 1 and nxt.isalpha()
                     and nxt not in _SINGLE_LETTER_GRAMMAR)
        if not (is_letter or nxt in _ROMAN_SUFFIX):
            continue
        for name in names:
            if _name_match(name, tokens[pos]):
                found.add((name.lower(), nxt))
    return frozenset(found)


def verify_against_evidence(
    answer_text: str, evidence_text: str
) -> tuple[AnswerStatus, tuple[str, ...], None]:
    """Confirm only if every exact claim is supported by the evidence.

    See ``_verify_against_evidence``; this wrapper only drops the
    per-call sentence-label memo afterwards so no token lists outlive
    the call.
    """
    try:
        return _verify_against_evidence(answer_text, evidence_text)
    finally:
        _SENTENCE_LABEL_CACHE.clear()


def _verify_against_evidence(
    answer_text: str, evidence_text: str
) -> tuple[AnswerStatus, tuple[str, ...], None]:
    """Confirm only if every exact claim is supported by the evidence.

    Raises ValueError (recorded upstream as UNKNOWN) when there is no
    evidence, nothing exact to check, or an unsupported claim — absence
    of support is abstention, not a verdict of falsehood.
    """
    answer_text = _as_text(answer_text, "answer_text")
    evidence_text = _as_text(evidence_text, "evidence_text")
    if not evidence_text.strip():
        raise ValueError("no evidence supplied; cannot confirm")
    _SENTENCE_LABEL_CACHE.clear()
    claims = extract_claims(answer_text)
    if not claims:
        raise ValueError("answer has no exact claims to verify")
    if len(claims) > _MAX_CLAIMS:
        raise ValueError(f"too many exact claims ({len(claims)} > {_MAX_CLAIMS})")
    # A 100k-digit "number" confirmed verbatim and bloated its snippet
    # to 100k chars; no real exact claim is this long (quotes cap at
    # 200 by extraction), so abstain instead of confirming noise.
    if any(len(claim) > 256 for claim in claims):
        raise ValueError("exact claim too long to verify")
    # Normalise and tokenise once, not once per claim per line: with 50
    # claims over a full recalled context repeated normalisation was
    # ~0.4 s of background CPU (measured 2026-12-15).
    normalised_lines = [
        (line.strip(), _normalise(line)) for line in evidence_text.splitlines()
    ]
    _check_enumeration_identity(
        answer_text, [raw for raw, _norm in normalised_lines])
    evidence_intro = _line_intro_labels(
        [norm for _raw, norm in normalised_lines])
    answer_norm_lines = [_normalise(line)
                         for line in answer_text.splitlines()]
    answer_intro = _line_intro_labels(answer_norm_lines)
    normalised_whole = _normalise(evidence_text)
    # Index every whole numeric token occurrence once, with its clause:
    # a token lookup is O(1), tokens stay whole ("10-12", "-5", "12%"),
    # and keeping all occurrences lets the anchor check try each
    # context, not just the first coincidence.
    token_positions: dict[str, list[tuple]] = {}
    for (raw, norm), intro in zip(normalised_lines, evidence_intro):
        for occurrence in _occurrences(norm, raw, intro):
            if not _WORD.match(occurrence[0]):
                token_positions.setdefault(occurrence[0], []).append(
                    occurrence)
    answer_occurrences = [
        occurrence
        for norm, intro in zip(answer_norm_lines, answer_intro)
        for occurrence in _occurrences(norm, prefix_labels=intro)]
    # Code identifiers are case-sensitive (Duet stress corpus).
    identifiers = [ident for ident in _IDENTIFIER.findall(answer_text)
                   if "_" in ident.strip("_")
                   or any(c.isupper() for c in ident[1:])]
    assigned = _ASSIGNED.findall(answer_text)
    identifiers += [ident for ident in assigned if ident not in identifiers]
    assigned_patterns = [
        re.compile(r"(?<![\w])" + re.escape(ident) + r"(?![\w])")
        for ident in assigned]
    identifier_patterns = [
        (re.compile(r"(?<![\w])" + re.escape(ident) + r"(?![\w])"),
         re.compile(r"(?<![\w])" + re.escape(ident) + r"(?![\w])",
                    re.IGNORECASE))
        for ident in identifiers]
    names = _proper_nouns(answer_text)
    # Sentence lists are only needed to check quoted claims; building
    # them for every numeric verification is wasted background CPU.
    quote_sentences: tuple | None = None
    qualifier_cache: dict[int, frozenset[str]] = {}
    # Per-sentence caches: recomputing these per candidate made a
    # 20000-number sentence quadratic again (Duet stress port).
    numeric_cache: dict[int, list[int]] = {}
    ev_token_set_cache: dict[int, set[str]] = {}
    suffix_cache: dict[tuple, object] = {}
    snippets: list[str] = []
    occurrences = 0
    for claim in claims:
        normalised_claim = _normalise(claim)
        if not _NUMERIC_CLAIM.fullmatch(normalised_claim):
            # "Не говорил «рост из малого»" does not support "говорил
            # «рост из малого»", and neither does another person's
            # identical quote: attribution and the whole qualifier
            # signature around the quote must match (see
            # _quote_snippets), as for numbers.
            if quote_sentences is None:
                quote_sentences = (
                    [sentence
                     for norm, intro in zip(answer_norm_lines, answer_intro)
                     for sentence in _sentences_with_intro(norm, intro)],
                    [(sentence, question, raw, labels)
                     for (raw, norm), intro
                     in zip(normalised_lines, evidence_intro)
                     for sentence, question, labels
                     in _sentences_with_intro(norm, intro)],
                )
            answer_sentences, evidence_sentences = quote_sentences
            snippets.extend(_quote_snippets(
                claim, answer_sentences, evidence_sentences, names))
            continue
        candidates = token_positions.get(normalised_claim, [])
        if not candidates:
            # Present only inside a larger token ("12" in "10-12") or
            # absent: either way the evidence never stated this claim.
            raise ValueError(f"unsupported exact claim: {claim!r}")
        # Every occurrence in the answer must anchor on its own clause;
        # one supported "450 ответов" must not carry an invented
        # "450 книг" later in the same answer. When the answer clause
        # offers two or more anchor words, one coincidental match
        # ("канон: 450 книг") is not enough — two must match.
        positions = [occurrence for occurrence in answer_occurrences
                     if occurrence[0] == normalised_claim] \
            or [(None, None, None, None, None, False, "", frozenset())]
        for (_token, clause, position, sentence_tokens, sentence_index,
             is_question, _raw, prefix_labels) in positions:
            occurrences += 1
            if occurrences > _MAX_CLAIMS:
                raise ValueError(
                    f"too many exact claims (>{_MAX_CLAIMS} occurrences)")
            anchors = _anchors(clause, position, _ANSWER_WINDOW) \
                if clause is not None else ()
            if not anchors and sentence_tokens is not None:
                # A date/number alone in its clause ("2025-01-01,
                # Project Northstar is active") has no clause anchors
                # and abstained even on verbatim evidence (BS,
                # 2026-12-15); fall back to its sentence. Only when
                # the clause offers nothing, so cross-clause borrowing
                # stays impossible where a clause states its own fact.
                anchors = _anchors(sentence_tokens, sentence_index,
                                   _ANSWER_WINDOW)
            required = 1 if len(anchors) <= 1 else 2
            # The qualifier signature must match sentence-wide, both
            # ways: a negated answer ("система не работает, код 17")
            # is not supported by positive evidence, and positive
            # answer is not supported by "не 450, а 260", a plan, a
            # hypothesis, "больше 450" or "450 тысяч" either. A
            # question on either side states no fact at all.
            qualifiers = (_qualifiers(sentence_tokens, sentence_index)
                          | prefix_labels) \
                if sentence_tokens is not None else None
            answer_unit = _unit(clause, position)
            # Answer-side sets do not depend on the candidate; computing
            # them per candidate was a second quadratic term.
            entity_letters = {
                token for token in (clause or ())
                if len(token) == 1 and token.isalpha()
                and token not in _SINGLE_LETTER_GRAMMAR}
            sentence_names = [
                name for name in names
                if sentence_tokens and any(
                    _name_match(name, token)
                    for token in sentence_tokens)]
            sentence_ids = {token for token in (sentence_tokens or ())
                            if _ID_TOKEN.match(token)}
            answer_suffixes = _name_suffixes(clause, sentence_names)
            if not anchors:
                # No anchor word: matched can never reach required, so
                # scanning every candidate occurrence is pure quadratic
                # waste on a many-equal-numbers sentence.
                raise ValueError(
                    f"unsupported exact claim: {claim!r} "
                    "(number present but its context does not match)")
            names_cache: dict[int, bool] = {}
            snippet = None
            for candidate in candidates:
                (_ev_token, ev_clause, token_idx, ev_sentence_tokens,
                 ev_sentence_index, ev_question, raw,
                 ev_prefix_labels) = candidate
                if is_question or ev_question:
                    continue
                ev_qualifiers = qualifier_cache.get(id(candidate))
                if ev_qualifiers is None:
                    ev_qualifiers = (_qualifiers(ev_sentence_tokens,
                                                 ev_sentence_index)
                                     | ev_prefix_labels)
                    qualifier_cache[id(candidate)] = ev_qualifiers
                if ev_qualifiers != qualifiers:
                    continue
                # A unit stated in the answer must match the evidence
                # exactly; a bare answer number is not contradicted by
                # an evidence unit (often a grammar letter: "номер 350
                # с текстом" — "с" is "with", not seconds).
                if answer_unit and _unit(ev_clause, token_idx) != answer_unit:
                    continue
                if identifier_patterns and any(
                        loose.search(raw) and not exact.search(raw)
                        for exact, loose in identifier_patterns):
                    continue
                # An assigned identifier's value must be stated on a line
                # naming that exact identifier, not a similar one
                # (MAX_L2_SOURCE_CHARS vs MAX_L2_SOURCES_PER_COMMUNITY).
                if assigned_patterns and not all(
                        pattern.search(raw) for pattern in assigned_patterns):
                    continue
                ev_words = _anchors(ev_clause, token_idx, _ANCHOR_WINDOW)
                if not ev_words:
                    # Enumeration fallback: in "sub-lieutenants get £280,
                    # brigadiers, £2,400" the second amount belongs to
                    # the segment after the previous number, not to the
                    # whole sentence (Verne rank_swap, Duet stress).
                    numeric = numeric_cache.get(id(ev_sentence_tokens))
                    if numeric is None:
                        numeric = [pos for pos, tok
                                   in enumerate(ev_sentence_tokens)
                                   if not _WORD.match(tok)
                                   and tok not in _CURRENCY]
                        numeric_cache[id(ev_sentence_tokens)] = numeric
                    if len(numeric) > 1:
                        start = max([pos + 1 for pos in numeric
                                     if pos < ev_sentence_index], default=0)
                        segment = ev_sentence_tokens[start:]
                        ev_words = _anchors(segment,
                                            ev_sentence_index - start,
                                            _ANCHOR_WINDOW)
                    else:
                        ev_words = _anchors(ev_sentence_tokens,
                                            ev_sentence_index, _ANCHOR_WINDOW)
                matched = sum(
                    1 for anchor in anchors
                    if any(_stem_match(anchor, word) for word in ev_words))
                # Names alone do not state the attribute: "скорость
                # 1504" is not supported by "расстояние 1504" for the
                # same person. If the answer names a topic, it must match.
                topic_anchors = [
                    anchor for anchor in anchors
                    if anchor not in _UNIT_CANON and anchor not in _UNITS
                    and not any(_name_match(name, anchor)
                                for name in sentence_names)]
                topic_ok = not topic_anchors or any(
                    any(_stem_match(anchor, word) for word in ev_words)
                    for anchor in topic_anchors)
                # Topic anchors are not entity identity: a contrastive
                # word in the answer clause ("первого", "другой") must
                # itself appear in the evidence clause (BE).
                contrastive_ok = all(
                    any(_stem_match(anchor, word) for word in ev_words)
                    for anchor in anchors
                    if anchor.startswith(_CONTRASTIVE_PREFIXES))
                # A lone entity letter in the answer clause ("проекта
                # B — 12 месяцев") must be stated in the evidence
                # clause itself; project A's 12 beside a later mention
                # of B does not support B's term (BD variant without
                # negation confirmed before this, 2026-12-15).
                entities_ok = not entity_letters or \
                    entity_letters.issubset(set(ev_clause))
                # A proper name stated in the answer sentence carrying
                # the number must be stated in the evidence sentence
                # carrying it too: "Автор — Кариф, ответов 450" is not
                # supported by "Автор — Велан, ответов 450. Кариф
                # упомянут рядом" (BJ, 2026-12-15). Names elsewhere in
                # the answer keep the whole-evidence presence check.
                # "Northstar" is not "Northstar-2": a digit-suffixed
                # token names a different entity, however close the
                # stem (BS, 2026-12-15).
                names_ok = names_cache.get(id(ev_sentence_tokens))
                if names_ok is None:
                    names_ok = all(
                        any(_name_match(name, token)
                            and not re.fullmatch(
                                re.escape(name) + r"-\d+.*", token)
                            for token in ev_sentence_tokens)
                        for name in sentence_names)
                    names_cache[id(ev_sentence_tokens)] = names_ok
                if sentence_ids:
                    ev_token_set = ev_token_set_cache.get(
                        id(ev_sentence_tokens))
                    if ev_token_set is None:
                        ev_token_set = set(ev_sentence_tokens)
                        ev_token_set_cache[id(ev_sentence_tokens)] = \
                            ev_token_set
                    ids_ok = sentence_ids.issubset(ev_token_set)
                else:
                    ids_ok = True
                suffix_key = (id(ev_clause), tuple(sentence_names))
                ev_suffixes = suffix_cache.get(suffix_key)
                if ev_suffixes is None:
                    ev_suffixes = _name_suffixes(ev_clause, sentence_names)
                    suffix_cache[suffix_key] = ev_suffixes
                suffix_ok = ev_suffixes == answer_suffixes
                if anchors and matched >= required and contrastive_ok \
                        and entities_ok and names_ok and ids_ok \
                        and suffix_ok and topic_ok:
                    snippet = raw[:_SNIPPET_CHARS]
                    break
            if snippet is None:
                raise ValueError(
                    f"unsupported exact claim: {claim!r} "
                    "(number present but its context does not match)")
            entry = f"{claim} ← {snippet}"
            if entry not in snippets:
                snippets.append(entry)
    # A true number must not carry an invented name beside it:
    # "живёт в Берлине, в каноне 450 ответов" is not confirmed by
    # Hamburg evidence stating the same 450.
    evidence_words: dict[str, list[str]] = {}
    if names:
        for token in _TOKEN.findall(normalised_whole):
            if _WORD.match(token):
                evidence_words.setdefault(token[:2], []).append(token)
            elif "-" in token and token[0].isalpha():
                # "covid-19" in evidence still states the name COVID.
                prefix = token.split("-", 1)[0]
                evidence_words.setdefault(prefix[:2], []).append(prefix)
    for name in names:
        if not any(_name_match(name, word)
                   for word in evidence_words.get(name[:2], ())):
            raise ValueError(
                f"unsupported proper name in answer: {name!r}")
    return AnswerStatus.CONFIRMED, tuple(snippets), None


def make_evidence_verifier(
    evidence_text: str,
) -> Callable[[AnswerEnvelope], Awaitable[tuple[AnswerStatus, tuple[str, ...], None]]]:
    """Adapt verify_against_evidence to the verify_in_background shape."""

    async def verifier(
        envelope: AnswerEnvelope,
    ) -> tuple[AnswerStatus, tuple[str, ...], None]:
        # CPU-bound and synchronous: run it in a worker thread. Called
        # inline it blocked the event loop, and verify_in_background's
        # wait_for could not time it out — a slow check delayed every
        # chat request instead of ending as UNKNOWN (Claude Duet,
        # 2026-12-15). The thread may finish late; its result is then
        # discarded and the answer stays UNKNOWN.
        return await asyncio.to_thread(
            verify_against_evidence, envelope.text, evidence_text)

    return verifier
