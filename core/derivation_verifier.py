"""Traceable derivation layer above the literal answer verifier.

Sandbox only.  A claim is confirmed here only when the returned result
carries a complete derivation whose inputs are exact evidence lines:
either the literal verifier already confirmed it and its snippets map
back to those lines, an anchored paraphrase window contains every
numeric/date/proper anchor of the claim with matching qualifiers, a
cued arithmetic/date computation recomputes the claimed value from
exact operands, or a deterministic structured solver recomputes a
JSON claim from the exact rows that define it.  Anything else abstains
as UNKNOWN.  No model output is ever treated as confirmation.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from fractions import Fraction
from itertools import combinations

from core.adaptive_answer import AnswerStatus
from core.text_utils import word_tokens
from core.answer_verifier import (
    _BOUNDS, _DIRECTION_WORDS, _PAST_COPULA, _POSSIBLE_WORDS, _REPORTED,
    _REPORTED_VERBS, _fold_seen_text, _strip_invisible,
    verify_against_evidence)

_MAX_LINES = 20000
_MAX_LINE_CHARS = 20000
_MAX_CLAIM_CHARS = 20000
# A derivation check must stay a bounded background verification, not an
# unbounded scan: 20k lines of 20k chars was a 400M-char evidence shell.
_MAX_EVIDENCE_CHARS = 1_000_000
_MAX_PARAPHRASE_WINDOWS = 2000


def _isinstance_safe(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped
    # verify_with_derivation verbatim with its secret (2026-12-17
    # probe: claim, evidence container, evidence item). Sync pure
    # classification, no await point: a forged BaseException is just
    # "not that type", i.e. an honest UNKNOWN abstention. Same mirror
    # as core.dedupe_review / core.memory_lifecycle.
    try:
        return isinstance(value, types)
    except BaseException:
        return False


@dataclass(frozen=True)
class SourceLine:
    index: int  # 1-based, in the evidence as supplied
    text: str


@dataclass(frozen=True)
class DerivationStep:
    operation: str
    description: str
    source_lines: tuple[SourceLine, ...]
    value: str | None = None


@dataclass(frozen=True)
class DerivationResult:
    status: AnswerStatus
    steps: tuple[DerivationStep, ...] = ()
    source_lines: tuple[SourceLine, ...] = ()
    computed_value: str | None = None
    abstain_reason: str | None = None
    literal_status: str = "unknown"
    method: str = "abstain"

    @property
    def confirmed(self) -> bool:
        return self.status is AnswerStatus.CONFIRMED


def _unknown(reason: str, literal_status: str = "unknown") -> DerivationResult:
    return DerivationResult(
        status=AnswerStatus.UNKNOWN, abstain_reason=reason,
        literal_status=literal_status)


def _confirmed(method, steps, computed=None, literal_status="unknown"):
    lines: list[SourceLine] = []
    seen = set()
    for step in steps:
        for line in step.source_lines:
            if line.index not in seen:
                seen.add(line.index)
                lines.append(line)
    if not steps or not lines:
        return _unknown("incomplete derivation trace", literal_status)
    return DerivationResult(
        status=AnswerStatus.CONFIRMED, steps=tuple(steps),
        source_lines=tuple(lines), computed_value=computed,
        literal_status=literal_status, method=method)


def _plain_str(value, max_chars: int) -> str | None:
    """Rebuild a str from its stored characters, bounded by raw length.

    A str subclass can lie in __len__/strip()/splitlines() and invent
    evidence lines that were never supplied; base-class reads cannot.
    """
    if not _isinstance_safe(value, str):
        return None
    try:
        # A stateful __class__ can pass the check above and stop
        # being a str by the base-class read; that is "not text",
        # an honest refusal, not an escaping TypeError.
        if str.__len__(value) > max_chars:
            return None
        return str.__getitem__(value, slice(None))
    except TypeError:
        return None


def _lines(evidence) -> list[SourceLine] | None:
    if _isinstance_safe(evidence, str):
        plain = _plain_str(evidence, _MAX_EVIDENCE_CHARS)
        if plain is None:
            return None
        raw = plain.splitlines()
    elif _isinstance_safe(evidence, (list, tuple)):
        # Snapshot through the base class: a list subclass __iter__ can
        # yield invented lines, and an endless one would hang the check.
        base = list if _isinstance_safe(evidence, list) else tuple
        try:
            count = base.__len__(evidence)
        except TypeError:
            return None
        if count > _MAX_LINES:
            return None
        raw = []
        budget = _MAX_EVIDENCE_CHARS
        for i in range(count):
            try:
                stored = base.__getitem__(evidence, i)
            except (TypeError, IndexError):
                return None
            item = _plain_str(stored, budget)
            if item is None:
                return None
            budget -= len(item)
            raw.extend(item.splitlines() or [""])
            if len(raw) > _MAX_LINES:
                return None
    else:
        return None
    if len(raw) > _MAX_LINES or any(len(x) > _MAX_LINE_CHARS for x in raw):
        return None
    return [SourceLine(i + 1, text) for i, text in enumerate(raw)]


def _norm(text: str) -> str:
    # The checked text is the seen text: invisible glyphs (blank
    # braille/Hangul fillers, private-use, noncharacters, format and
    # enclosing marks) split qualifier/number words past every check
    # while rendering identically -- "n<blank>ot" hid a negation and
    # "1,<blank>000" hid the ambiguous thousands separator, so a
    # positive claim confirmed against negated evidence and a total
    # of 1 against 1,000 (2026-12-15).  Stripping joins the word the
    # reader sees, exactly as the literal verifier already does.
    # The same seen-text fold as the literal verifier, not full
    # NFKC (2026-12-16): compat letters and homoglyphs state the
    # word they render as ("nоt" is a negation), while numeric
    # glyphs stay distinct quantities -- NFKC folded ４５０ into 450
    # and 10² into 102, confirming a different quantity.
    text = _strip_invisible(_fold_seen_text(_strip_invisible(text)))
    text = text.replace("−", "-").casefold()
    text = text.replace("ё", "е")
    return re.sub(r"\s+", " ", text).strip()


_TOKEN = re.compile(r"[a-zа-я0-9]+(?:[.,:/-][a-zа-я0-9]+)*%?|[%$€£₽]")
_WORD = re.compile(r"[a-zäöüßа-я]+(?:-[a-zäöüßа-я]+)*")
_WORD_LETTERS = frozenset("abcdefghijklmnopqrstuvwxyzäöüß"
                          "абвгдежзийклмнопрстуфхцчшщъыьэюя")


def _exotic_anchors(norm: str) -> list[str]:
    """Whole words the [a-zäöüßа-я] tokeniser cannot see.

    A Hindi/Bengali/CJK subject vanished from every anchor list, so
    the bare number confirmed any line carrying it ("भाषा समूह में
    100 लोग हैं" on "Beta has 100 users", 2026-12-16); a mixed
    "Alpha भाषा ..." likewise dropped the mark-script subject.
    Such words anchor whole (central mark-aware word_tokens).  A
    word with a >=3-letter visible fragment (café -> caf, résumé ->
    sum) keeps the established accent-fold behaviour and is not
    re-anchored; Київ (ки+в) and naïve (na+ve) are.
    """
    if norm.isascii():
        return []
    if not any((ch.isalpha() and ch not in _WORD_LETTERS)
               or unicodedata.category(ch) in ("Mn", "Mc")
               for ch in set(norm)):
        return []
    anchors: list[str] = []
    for tok in word_tokens(norm, include_digits=False):
        if _WORD.fullmatch(tok):
            continue
        frags = _WORD.findall(tok)
        if frags and max(len(f) for f in frags) >= 3:
            continue
        if len(tok) < 2 and unicodedata.category(tok[0]) != "Lo":
            continue
        if tok not in anchors:
            anchors.append(tok)
    return anchors


def _tokens(text: str) -> list[str]:
    norm = _norm(text)
    return _TOKEN.findall(norm) + _exotic_anchors(norm)


# ---------------------------------------------------------------- numbers
_NUMBER_WORDS = {}
for _words, _val in [
    ("zero null ноль", 0), ("one ein eins eine einen einem einer eines "
     "один одна одно", 1),
    ("two zwei два две", 2), ("three drei три", 3),
    ("four vier четыре", 4), ("five fünf пять", 5),
    ("six sechs шесть", 6), ("seven sieben семь", 7),
    ("eight acht восемь", 8), ("nine neun девять", 9),
    ("ten zehn десять", 10), ("eleven elf одиннадцать", 11),
    ("twelve zwölf двенадцать", 12),
]:
    for _w in _words.split():
        _NUMBER_WORDS[_w] = Fraction(_val)
# German "ein" is also an article; only count it before a unit/noun anchor
# is handled by requiring numeric claims to be explicit elsewhere.  Drop
# the ambiguous article forms from standalone numeric extraction.
for _w in ("ein", "eine", "einen", "einem", "einer", "eines"):
    _NUMBER_WORDS.pop(_w, None)

_MONTHS = {}
for _i, _names in enumerate([
        "january januar января январь jan", "february februar февраля февраль feb",
        "march märz марта март mar", "april april апреля апрель apr",
        "may mai мая май", "june juni июня июнь jun",
        "july juli июля июль jul", "august august августа август aug",
        "september september сентября сентябрь sep sept",
        "october oktober октября октябрь oct",
        "november november ноября ноябрь nov",
        "december dezember декабря декабрь dec"], start=1):
    for _n in _names.split():
        _MONTHS[_n] = _i

# ASCII digits only: \d also matches fullwidth/other-script digits,
# folding a distinct quantity (４５０) into a plain one (450).
_NUM_RE = re.compile(
    r"(?<![\w.,:/-])([-+]?[0-9]+(?:[.,][0-9]+)?(?:/[0-9]+)?)"
    r"\s*(%|prozent|percent|per\s+cent|процент\w*)?")


def _has_nonplain_numeric_glyph(text: str) -> bool:
    """A numeric glyph that is not a plain ASCII digit (４５０, 10², ½).

    Such a quantity is a distinct claim, as in the literal verifier;
    a paraphrase/arithmetic/date check must not confirm it on the
    surrounding words or on the ASCII prefix alone.
    """
    return any(ord(ch) > 127
               and unicodedata.category(ch).startswith("N")
               for ch in _strip_invisible(text))


def _parse_number(token: str) -> Fraction | None:
    token = token.strip().replace(",", ".")
    try:
        if "/" in token:
            a, b = token.split("/", 1)
            return Fraction(int(a), int(b))
        return Fraction(token)
    except (ValueError, ZeroDivisionError):
        return None


def _numeric_values(text: str) -> list[tuple[Fraction, bool]]:
    """(value, is_percent) for digits and number words, in order."""
    out: list[tuple[Fraction, bool]] = []
    norm = _norm(text)
    spans = []
    for m in _NUM_RE.finditer(norm):
        val = _parse_number(m.group(1))
        if val is not None:
            spans.append((m.start(), val, bool(m.group(2))))
    for m in _WORD.finditer(norm):
        if m.group(0) in _NUMBER_WORDS:
            tail = norm[m.end():m.end() + 12]
            pct = bool(re.match(
                r"\s*(%|prozent|percent|per\s+cent|процент)", tail))
            spans.append((m.start(), _NUMBER_WORDS[m.group(0)], pct))
    spans.sort()
    return [(v, p) for _s, v, p in spans]


_AMBIGUOUS_NUMBER = re.compile(
    r"(?<![\w.,:/-])[-+]?[1-9][0-9]*[.,][0-9]{3}(?![0-9])")
# Numeric forms the plain parser truncates to an ASCII prefix:
# "42e1" read as 42, "0x2A" as 0, "42_000"/"42k"/"42 thousand" as
# 42, "1'000" as 1, "1/-2" as 1 and 2, "1/0" dropped entirely --
# each false-confirmed a recomputed total (2026-12-16).  Never
# guess a reading: such a claim/operand abstains here; the literal
# layer still confirms verbatim text.
_NONPLAIN_NUMBER = re.compile(
    r"(?<![\w.,:/-])[-+]?[0-9]+(?:[.,][0-9]+)?[eE][+-]?[0-9]+"
    r"|(?<![\w])0[xX][0-9a-fA-F]+"
    r"|(?<![\w.,:/-])[0-9][0-9_]*_[0-9_]+"
    r"|(?<![\w.,:/-])[0-9]+'[0-9]{3}\b"
    r"|(?<![\w.,:/-])[0-9]+(?:[.,][0-9]+)?[a-zа-я]\b"
    r"|(?<![\w.,:/-])[0-9]+\s+(?:thousand|million|billion|тысяч\w*|"
    r"миллион\w*|миллиард\w*)\b"
    r"|[0-9]+\s*/\s*[-+]?[0-9]+"
    r"|[0-9]+\s*/\s*0+(?![0-9])"
    # Space-grouped thousands ("1 000", NBSP/thin space collapse to a
    # plain space in _norm) and the Arabic thousands separator were
    # read as head + zero operands, confirming "total is 1" from a
    # 1 000 budget (2026-12-16).  A range on either side ("10-12",
    # "10–12", "10 to 12") is not two operands nor its left end, and
    # a dot/colon tail ("1.2.3", "10:30", "1:2") is not its head.
    r"|(?<![\w.,:/-])[1-9][0-9]{0,2}(?: [0-9]{3})+(?![0-9])"
    r"|[0-9]٬[0-9]{3}(?![0-9])"
    r"|[0-9]+\s*[-–—]\s*[0-9]+"
    r"|[0-9]+\s+(?:to|bis|до)\s+[0-9]+"
    r"|[0-9]+(?:[.:][0-9]+){2,}"
    r"|[0-9]+:[0-9]+")
# Sign / percent / slash glyph twins around plain digits: the parser
# read the ASCII digits and dropped the glyph, so a fullwidth or
# en-dash minus before 5 confirmed +5, a per-mille/fullwidth-percent
# tail confirmed a bare 5, and a fraction-slash 1⁄2 confirmed both
# ends (2026-12-16).  Like fullwidth digits these state a distinct
# quantity -- never fold them into ASCII; the identical glyph token
# on both sides still confirms through the literal trace guard.
_NONPLAIN_GLYPH_TOKEN = re.compile(
    r"[\uff0d\ufe63\u2010\u2011\u2012\u2013\u2014\u2043]\s*[0-9]+"
    r"|[0-9]+(?:[.,][0-9]+)?\s*[\u2030\u2031\uff05\ufe6a\u066a]"
    r"|[0-9]+\s*[\u2044\u2215\uff0f\ufe68\u29f5]\s*[0-9]+")


def _nonplain_glyph_signature(text: str) -> tuple[str, ...]:
    """Sorted glyph-token multiset, for claim/evidence comparison."""
    return tuple(sorted(
        re.sub(r"\s+", "", m.group(0))
        for m in _NONPLAIN_GLYPH_TOKEN.finditer(_norm(text))))


def _has_ambiguous_number(text: str) -> bool:
    """1,000 / 1.000: thousands separator or decimal?  Never guess.

    Arithmetic on a guessed reading false-confirmed "total is 1" from
    "budget is 1,000"; an ambiguous operand makes the check abstain.
    Nonplain forms the parser would truncate (42e1, 0x2A, 42k) are
    the same class.
    """
    norm = _norm(text)
    # A plain fraction "1/2" is exact and parsed whole; only a signed
    # or zero denominator is nonplain, so strip plain fractions first.
    norm = re.sub(r"(?<![\w.,:/-])[0-9]+/[1-9][0-9]*(?![\w/])", " ", norm)
    # Exact dates are anchors, not ranges/versions: strip ISO and
    # dotted dates so the range/dot-tail patterns below do not make
    # every dated claim abstain.
    norm = re.sub(r"\b[0-9]{4}-[0-9]{2}-[0-9]{2}\b", " ", norm)
    norm = re.sub(r"\b[0-9]{1,2}\.[0-9]{1,2}\.[0-9]{4}\b", " ", norm)
    return bool(_AMBIGUOUS_NUMBER.search(norm)
                or _NONPLAIN_NUMBER.search(norm)
                or _NONPLAIN_GLYPH_TOKEN.search(norm))


def _dates(text: str) -> list[tuple[int, int, int]]:
    norm = _norm(text)
    found = []
    for m in re.finditer(r"\b([0-9]{4})-([0-9]{2})-([0-9]{2})\b", norm):
        found.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    months = "|".join(sorted(_MONTHS, key=len, reverse=True))
    for m in re.finditer(
            rf"\b([0-9]{{1,2}})\.?\s+({months})\s+([0-9]{{4}})\b", norm):
        found.append((int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1))))
    for m in re.finditer(
            rf"\b({months})\s+([0-9]{{1,2}}),?\s+([0-9]{{4}})\b", norm):
        found.append((int(m.group(3)), _MONTHS[m.group(1)], int(m.group(2))))
    for m in re.finditer(rf"\b({months})\s+([0-9]{{4}})\b", norm):
        found.append((int(m.group(2)), _MONTHS[m.group(1)], 0))
    out = []
    for year, month, day in found:
        if day == 0:
            if 1 <= month <= 12:
                out.append((year, month, day))
            continue
        try:
            datetime(year, month, day)
        except ValueError:
            continue  # 31 February is not a date anchor
        out.append((year, month, day))
    return out


# ------------------------------------------------------------- paraphrase
_STOP = frozenset(
    "the a an is are was were be been of to in on for and or with as by at "
    "from it its this that will would can has have had der die das den dem "
    "des ein eine einen einem einer und oder ist sind war wird werden von "
    "zu zum zur in im am an auf für mit als auch sich es er sie wir "
    "и в на с по для что это как из у о об от до за не но а же был была "
    "были есть будет будут".split())
# Claim words that paraphrase source wording; they anchor nothing alone.
# Meaning-bearing verbs are NOT generic: defines/prohibits, allocates,
# targets, connects and darf/dürfen (may) sat here, so "Alpha prohibits
# Beta 100" confirmed on "Alpha defines Beta 100" -- the verb carrying
# the claim's sense was treated as interchangeable noise (2026-12-16).
# They anchor as content now (stem matching keeps inflections honest:
# prohibits ~ prohibited).  rises/falls and below/above stay: the
# qualifier signature already separates those poles.
# funding/dated/indicative sat here too: "Alpha funding is 100"
# confirmed on budget evidence, "dated 100" on "funding 100", and
# indicative swapped with definitive/plain (2026-12-16).  They anchor
# as content / qualifier now; the same word both sides still confirms.
_GENERIC = frozenset(
    "rises rise falls fall "
    "total below above over under more less "
    "heißt heisst gilt beziehen bezieht sich hat haben wird "
    "werden beteiligt überschreiten ueberschreiten bisherigen "
    "составляет равен равна равно составляет".split())
_QUALIFIERS = {
    # "cannot"/contractions ("isn't", "doesn't") and without/ohne/без
    # negated the fact while the signature saw no negation, so a plain
    # claim confirmed on "Alpha cannot be the owner" (2026-12-16).
    # Contractions are matched on the normalised text in
    # _qualifier_signature: tokenisation splits "can't" into can+t.
    "neg": ("not never no cannot without nicht kein keine niemals "
            "keineswegs keinesfalls ohne не нет нельзя никогда без").split(),
    # will is future, planned/expected/scheduled/intends is plan:
    # one label strengthened plan evidence into a will claim, and
    # expected/intends/scheduled/plans-to evidence confirmed a plain
    # claim (2026-12-16).  "plans to"/"set to" are phrase labels.
    "plan": ("planned planning plan expected expects scheduled "
             "intends intend intended geplant планируется").split(),
    "future": "will wird werden будет будут".split(),
    # Indicative states no exact fact, like possible/approx: it
    # swapped with definitive/plain and indicative operands
    # recomputed an exact total (2026-12-16).
    "indicative": "indicative".split(),
    # Modal hedges are not the plain fact: might/could/should/likely
    # confirmed a plain owner claim here; the literal layer already
    # knew might (_POSSIBLE_WORDS, shared, not copied).
    "possible": sorted(set(
        "maybe perhaps possibly probably might could should likely "
        "vielleicht möglicherweise könnte sollte dürfte возможно "
        "вероятно может".split()) | _POSSIBLE_WORDS),
    # Bound words the literal layer already bounds (_BOUNDS, merged in
    # _qualifier_signature) plus German/English forms it lacks:
    # mindestens/höchstens/capped confirmed a plain quantity, and
    # English maximum/minimum carried only a dir: label, which the
    # operand check stripped -- a maximum operand recomputed as exact
    # while Russian максимум already abstained (2026-12-16).
    "bound_gt": "over above more свыше больше более выше über".split(),
    "bound_lt": "below under less ниже меньше менее unter".split(),
    "bound_max": "maximum max höchstens maximal capped within".split(),
    "bound_min": "minimum min mindestens minimal".split(),
    "approx": "about around approximately circa etwa ungefähr около примерно".split(),
    # A hypothetical/example operand states no fact: "If Alpha budget
    # were 40 euros" and "Example only: 40" recomputed as exact
    # operands (2026-12-16).
    "hypothetical": "if would hypothetical example если бы например".split(),
    # Shared vocabulary with the literal verifier (2026-12-16): the
    # paraphrase signature lacked reported/outdated, so hedged or
    # past evidence confirmed a plain present claim here after the
    # literal layer had learned to abstain.
    "reported": sorted(_REPORTED | _REPORTED_VERBS),
    "outdated": sorted(_PAST_COPULA | {"had", "war", "waren",
                                        "formerly", "previously",
                                        "раньше", "ранее", "прежде"}),
}
_UNIT_SYNONYMS = [
    {"eur", "euro", "euros", "€"}, {"usd", "dollar", "dollars", "$"},
    {"billion", "milliarden", "миллиард", "миллиарда", "миллиардов"},
    {"million", "millionen", "миллион", "миллиона", "миллионов"},
    {"year", "years", "jahre", "jahren", "jahr", "год", "года", "лет"},
    {"percent", "prozent", "процент", "процента", "процентов", "%"},
    # Measure/currency units (2026-12-16): short units fell out of
    # the paraphrase content anchors (len >= 3), so "10 km" on
    # "10 miles" and "10 kg" on "10 pounds" CONFIRMED; the groups
    # also let _word_matches state km == kilometers, never miles.
    {"rub", "ruble", "rubles", "рубль", "рубля", "рублей", "₽"},
    {"pound", "pounds", "фунт", "фунта", "фунтов"},
    {"km", "км", "kilometer", "kilometers", "kilometre",
     "kilometres", "километр", "километра", "километров"},
    {"mile", "miles", "миля", "мили", "миль", "милю"},
    {"meter", "meters", "metre", "metres", "метр", "метра",
     "метров", "метры"},
    {"foot", "feet", "фут", "фута", "футов"},
    {"cm", "см", "centimeter", "centimeters", "centimetre",
     "centimetres", "сантиметр", "сантиметра", "сантиметров"},
    {"mm", "мм", "millimeter", "millimeters", "millimetre",
     "millimetres", "миллиметр", "миллиметра", "миллиметров"},
    {"kg", "кг", "kilogram", "kilograms", "килограмм",
     "килограмма", "килограммов"},
    {"gram", "grams", "грамм", "грамма", "граммов"},
    {"ton", "tons", "tonne", "tonnes", "тонна", "тонны", "тонн"},
    {"liter", "liters", "litre", "litres", "литр", "литра",
     "литров", "литры"},
    {"gallon", "gallons", "галлон", "галлона", "галлонов"},
]


def _stem(word: str) -> str:
    return word[:6] if len(word) > 7 else word


def _word_matches(claim_word: str, window_tokens: set[str]) -> bool:
    if claim_word in window_tokens:
        return True
    for group in _UNIT_SYNONYMS:
        if claim_word in group and window_tokens & group:
            return True
    stem = _stem(claim_word)
    if len(stem) >= 5:
        return any(tok.startswith(stem) or stem.startswith(_stem(tok))
                   for tok in window_tokens if len(tok) >= 5)
    return False


# Phrase bounds the literal verifier labels min/max/up_to: the
# paraphrase signature knew only single bound words, so a bare
# "100 users joined" confirmed on "at most 100 users joined"
# (2026-12-16). Ordered token pairs, labels stay distinct like
# the literal layer (up_to is not max).
_PHRASE_BOUNDS = {
    ("at", "least"): "bound_min", ("не", "менее"): "bound_min",
    ("at", "most"): "bound_max", ("не", "более"): "bound_max",
    ("up", "to"): "bound_up_to",
    ("used", "to"): "outdated",
    ("plans", "to"): "plan", ("plan", "to"): "plan",
    ("set", "to"): "plan",
}


def _qualifier_signature(text: str) -> frozenset[str]:
    norm = _norm(text)
    # A combining mark (Mn) inside a qualifier splits it past every
    # word list while the reader still sees the word: "n<U+0301>ot",
    # "н<U+0301>е", "n<U+0301>icht" and "pl<U+0301>anned" confirmed a
    # plain claim against negated/planned evidence (2026-12-16).  The
    # signature therefore also reads the Mn-stripped spelling; only
    # qualifier labels are taken from it, content anchors and
    # quantities keep their exact marks (café stays café).
    variants = [norm]
    if not norm.isascii():
        stripped = "".join(
            ch for ch in norm if unicodedata.category(ch) != "Mn")
        if stripped != norm:
            variants.append(stripped)
    ordered = [tok for variant in variants
               for tok in _TOKEN.findall(variant)]
    # _TOKEN has no umlauts, so German qualifiers split past the word
    # lists ("höchstens" -> h+chstens, "über"/"ungefähr" likewise);
    # _WORD tokens carry them whole (2026-12-16).
    toks = set(ordered) | {tok for variant in variants
                           for tok in _WORD.findall(variant)}
    labels = {name for name, words in _QUALIFIERS.items()
              if toks & set(words)}
    for variant in variants:
        seq = _TOKEN.findall(variant)
        labels |= {_PHRASE_BOUNDS[pair]
                   for pair in zip(seq, seq[1:])
                   if pair in _PHRASE_BOUNDS}
    if "минимум" in toks:
        labels.add("bound_min")
    if "максимум" in toks:
        labels.add("bound_max")
    # The literal layer's bound vocabulary is the same axis, not a
    # second copy: exceeds/fewer/within/circa bounded a plain claim
    # there but confirmed it in the paraphrase signature here.
    labels |= {{"gt": "bound_gt", "lt": "bound_lt",
                "approx": "approx", "min": "bound_min",
                "max": "bound_max"}[_BOUNDS[tok]]
               for tok in toks if tok in _BOUNDS}
    # Contracted negation states no plain fact ("isn't", "can't",
    # "won't"): the tokeniser splits it past every word list.
    if any(re.search(r"\b[a-z]+n['’]t\b", variant)
           for variant in variants):
        labels.add("neg")
    # Symbolic bounds/approximation state no exact quantity either:
    # ">42", "≠42", "42+" claims and "≥40" / "~40" / "40ish" operands
    # recomputed as plain exact numbers (2026-12-16).  The same
    # symbol on both sides keeps the paraphrase signature equal;
    # arithmetic blocking stops recomputation.
    if any(re.search(
            r"(?<![\w])(?:>|≥|≳|≫)\s*-?[0-9]|[0-9]\s*\+(?!\s*[0-9])",
            variant) for variant in variants):
        labels.add("bound_gt")
    if any(re.search(r"(?<![\w])(?:<|≤|≲|≪)\s*-?[0-9]", variant)
           for variant in variants):
        labels.add("bound_lt")
    if any(re.search(r"(?<![\w])(?:~|≈|±)\s*-?[0-9]|[0-9]ish\b",
                     variant) for variant in variants):
        labels.add("approx")
    if any(re.search(r"≠\s*-?[0-9]", variant) for variant in variants):
        labels.add("bound_ne")
    # Direction/antonym poles are qualifiers too (shared vocabulary
    # with the literal verifier): "fell to 100" is not "rose to 100".
    labels |= {_DIRECTION_WORDS[tok] for tok in toks
               if tok in _DIRECTION_WORDS}
    # The shared direction vocabulary labels prohibited/forbidden but
    # not the active verb: a plain "Alpha Beta 100" claim confirmed
    # on "Alpha prohibits Beta 100" evidence while the prohibited
    # spelling abstained (2026-12-16).  Same pole, every inflection.
    if toks & {"prohibit", "prohibits", "prohibiting"}:
        labels.add("dir:forbidden")
    return frozenset(labels)


def _claim_blocking(text: str) -> frozenset[str]:
    """Labels that stop recomputation of a claim: direction/quantifier
    poles are not recomputed by arithmetic, so "total fell to 110"
    must not confirm from parts alone. Unit labels never block: the
    percent cue already enforces the claimed percent flag, and
    "percent change" itself carries the percent word."""
    return frozenset(label for label in _qualifier_signature(text)
                     if not label.startswith("unit:"))


# Direction/quantifier poles that state no exact present operand:
# a maximum/minimum is a bound, may/must/forbidden/optional/possible
# is modal, tomorrow is not yet, half/double rescales the number,
# unknown/some/none/many/few do not pin one exact part.  Stripping
# every dir:/quant: label recomputed all of these as exact operands
# and confirmed the total (2026-12-16); movement poles ("price rose
# to 100") and first/left/north still state the exact operand.
_INEXACT_OPERAND_LABELS = frozenset({
    "dir:maximum", "dir:minimum", "dir:may", "dir:must",
    "dir:forbidden", "dir:optional", "dir:possible", "dir:impossible",
    "dir:tomorrow", "dir:half", "dir:double", "dir:unknown",
    "quant:some", "quant:none", "quant:many", "quant:few",
    "quant:majority", "quant:minority",
})


def _operand_blocking(text: str) -> frozenset[str]:
    """Labels that make an operand inexact: the original
    negation/plan/bound qualifiers plus the inexact direction/
    quantifier poles above. "Alpha first 100 euros" and
    "price rose to 100" still state an exact operand. A past operand
    ("revenue was 80") is exact history a percent change recomputes
    from; a reported one ("reportedly 80") is not."""
    labels = frozenset(
        label for label in _qualifier_signature(text)
        if label != "outdated"
        and (label in _INEXACT_OPERAND_LABELS
             or not label.startswith(("dir:", "quant:", "unit:"))))
    # A question states no operand: "Is Alpha budget 40 euros?"
    # recomputed as an exact 40 (2026-12-16).
    if "?" in text:
        labels |= {"question"}
    return labels


def _proper_anchors(claim: str) -> list[str]:
    anchors = []
    for tok in re.findall(r"[A-Za-zÄÖÜА-ЯЁ][A-Za-zÄÖÜäöüßА-Яа-яЁё0-9-]*",
                          _strip_invisible(claim)):
        if tok[0].isupper() and _norm(tok) not in _STOP and _norm(tok) not in {"der","die","das","the","das","die"}:
            anchors.append(_norm(tok))
    return anchors


def _paraphrase(claim: str, lines: list[SourceLine]):
    if _has_ambiguous_number(claim) \
            or _has_nonplain_numeric_glyph(claim):
        return None
    # A derivation-cue claim is not a paraphrase of a part line:
    # "Alpha total is 2" confirmed on the reserve line (2026-12-16).
    # Without a line stating the cue itself, only arithmetic may
    # confirm it.
    claim_norm = _norm(claim)
    cue_words = next(
        (words for _name, words in _CUES
         if any(re.search(r"(?<![a-zäöüßа-я])" + re.escape(w)
                          + r"(?![a-zäöüßа-я])", claim_norm)
                for w in words)), None)
    if cue_words is not None and not any(
            re.search(r"(?<![a-zäöüßа-я])" + re.escape(w)
                      + r"(?![a-zäöüßа-я])", _norm(line.text))
            for line in lines for w in cue_words):
        return None
    # A range is one exact claim, not its left end: _NUM_RE reads
    # only 10 out of "10-12" (12 is dash-preceded), so the paraphrase
    # confirmed a bare "10" evidence (2026-12-16).  The literal
    # layer still confirms the same range verbatim.
    if re.search(r"(?<![\w.,])[0-9]+\s*[-–—]\s*[0-9]+(?![\w])",
                 _norm(claim)):
        return None
    claim_nums = _numeric_values(claim)
    claim_dates = _dates(claim)
    date_parts = {Fraction(x) for d in claim_dates for x in d if x}
    plain_nums = [(v, p) for v, p in claim_nums
                  if p or v not in date_parts or len(claim_dates) == 0]
    unit_words = set().union(*_UNIT_SYNONYMS)
    content = [w for w in _WORD.findall(_norm(claim))
               if w not in _STOP and w not in _GENERIC
               and w not in _NUMBER_WORDS and w not in _MONTHS
               and (len(w) >= 3 or w in unit_words)]
    content += [w for w in _exotic_anchors(claim_norm)
                if w not in _STOP and w not in _GENERIC]
    proper = _proper_anchors(claim)
    if not content and not plain_nums and not claim_dates:
        return None
    claim_qual = _qualifier_signature(claim)
    norm_lines = [_norm(line.text) for line in lines]
    anchors = set(content) | set(proper)
    # Lazy per-line tokenisation: tokenising every line of a large
    # evidence set cost ~17s at 5k long lines.  A cheap substring
    # prefilter (anchor prefix / unit synonym / any digit or number
    # word / month name) is a superset of the exact relevance test,
    # so only candidate windows are tokenised.
    needles = set()
    for anchor in anchors:
        needles.add(anchor[:5])
        for group in _UNIT_SYNONYMS:
            if anchor in group:
                needles.update(group)
    numeric_patterns = []
    for value, _pct in plain_nums:
        needles.update(word for word, word_value in _NUMBER_WORDS.items()
                       if word_value == value)
        if value.denominator == 1:
            numeric_patterns.append(re.compile(
                rf"(?<!\d){value.numerator}(?:[.,]0+)?(?!\d)"))
        else:
            numeric_patterns.append(re.compile(
                rf"(?<!\d){value.numerator}/{value.denominator}(?!\d)"))
    if claim_dates:
        months = {month for _y, month, _d in claim_dates}
        needles.update(name for name, month in _MONTHS.items()
                       if month in months)

    def line_relevant(i: int) -> bool:
        norm = norm_lines[i]
        if any(pattern.search(norm) for pattern in numeric_patterns):
            return True
        return any(needle in norm for needle in needles)

    _token_cache: dict[int, list[str]] = {}
    _num_cache: dict[int, list] = {}
    _date_cache: dict[int, list] = {}

    def token_line(i: int) -> list[str]:
        if i not in _token_cache:
            _token_cache[i] = _tokens(lines[i].text)
        return _token_cache[i]

    def num_line(i: int) -> list:
        if i not in _num_cache:
            _num_cache[i] = _numeric_values(lines[i].text)
        return _num_cache[i]

    def date_line(i: int) -> list:
        if i not in _date_cache:
            _date_cache[i] = _dates(lines[i].text)
        return _date_cache[i]

    relevant = [i for i in range(len(lines)) if line_relevant(i)]
    starts = sorted({max(0, i - 4) for i in relevant} |
                    {i for i in relevant})
    if len(starts) > _MAX_PARAPHRASE_WINDOWS:
        return None  # too broad to verify boundedly; abstain, don't hang
    for start in starts:
        window_tokens: list[str] = []
        window_nums: list = []
        window_dates: list = []
        for end in range(start, min(start + 5, len(lines))):
            window_tokens.extend(token_line(end))
            window_nums.extend(num_line(end))
            window_dates.extend(date_line(end))
            if plain_nums and any(
                    window_nums.count(item) < plain_nums.count(item)
                    for item in set(plain_nums)):
                continue
            if claim_dates and any(
                    window_dates.count(d) < claim_dates.count(d)
                    for d in set(claim_dates)):
                continue
            token_set = set(window_tokens)
            if proper and not all(
                    _word_matches(p, token_set) for p in proper):
                continue
            if not all(_word_matches(w, token_set) for w in content):
                continue
            if any(_has_ambiguous_number(lines[i].text)
                   or _has_nonplain_numeric_glyph(lines[i].text)
                   for i in range(start, end + 1)):
                continue
            window_text = " ".join(norm_lines[start:end + 1])
            if _qualifier_signature(window_text) != claim_qual:
                continue
            if claim_qual:
                # A qualifier borrowed from a neighbouring subject must
                # not carry the claim ("Beta is not the owner" + "Alpha
                # is the owner" confirmed "Alpha is not the owner"):
                # qualifier, proper anchors and numbers must co-occur
                # on one exact line.
                local = False
                for i in range(start, end + 1):
                    toks = set(token_line(i))
                    if _qualifier_signature(lines[i].text) != claim_qual:
                        continue
                    if proper and not all(
                            _word_matches(p, toks) for p in proper):
                        continue
                    if plain_nums and any(
                            num_line(i).count(item) < plain_nums.count(item)
                            for item in set(plain_nums)):
                        continue
                    local = True
                    break
                if not local:
                    continue
            # Anchor span: choose occurrences minimising span; reject if
            # anchors are scattered or another numeric value intervenes
            # (Principle 1 Fairness / Principle 2 Privacy must not carry
            # "Principle 1 is Privacy").
            positions: list[list[int]] = []
            for anchor in list(dict.fromkeys(content + proper)):
                hits = [i for i, tok in enumerate(window_tokens)
                        if _word_matches(anchor, {tok})]
                if hits:
                    positions.append(hits)
            num_positions = []
            _tok_nums: dict[str, list] = {}
            for item in plain_nums:
                hits = []
                for i, tok in enumerate(window_tokens):
                    if tok not in _tok_nums:
                        _tok_nums[tok] = _numeric_values(tok)
                    if _tok_nums[tok] == [item] or \
                            (tok in _NUMBER_WORDS and
                             (_NUMBER_WORDS[tok], item[1]) == item):
                        hits.append(i)
                if hits:
                    num_positions.append(hits)
            all_positions = positions + num_positions
            if all_positions:
                lo = min(min(h) for h in all_positions)
                hi = max(max(h) for h in all_positions)
                # Greedy closest cluster around each possible start.
                # Nearest hit per anchor via bisect, not a full scan:
                # a repeated anchor word in a long window made this
                # O(seeds x hits) (~0.38s at 1600 repeats, minutes at
                # the 5x20k-char window cap, 2026-12-16).  Ties keep
                # the smaller hit, exactly as min() over sorted hits.
                best_span = hi - lo
                best_pair = (lo, hi)
                for seed in sorted({h for hits in all_positions for h in hits}):
                    chosen = []
                    for hits in all_positions:
                        at = bisect_left(hits, seed)
                        if at == 0:
                            chosen.append(hits[0])
                        elif at == len(hits):
                            chosen.append(hits[-1])
                        elif seed - hits[at - 1] <= hits[at] - seed:
                            chosen.append(hits[at - 1])
                        else:
                            chosen.append(hits[at])
                    span = max(chosen) - min(chosen)
                    if span < best_span:
                        best_span = span
                        best_pair = (min(chosen), max(chosen))
                if best_span > 32:
                    continue
                lo, hi = best_pair
                intervening = _numeric_values(
                    " ".join(window_tokens[lo:hi + 1]))
                allowed = list(plain_nums) + [
                    (Fraction(x), False) for d in claim_dates
                    for x in d if x]
                extras = [item for item in intervening
                          if intervening.count(item) > allowed.count(item)]
                if extras:
                    continue
            identity = re.match(
                r"^(.+?)\s+(\d+(?:\.\d+)?)\s+(?:is|ist|=|:)\s+(.+?)\.?$",
                _norm(claim))
            if identity:
                left = [w for w in _WORD.findall(identity.group(1))
                        if w not in _STOP]
                left += _exotic_anchors(identity.group(1))
                right = [w for w in _WORD.findall(identity.group(3))
                         if w not in _STOP]
                right += _exotic_anchors(identity.group(3))
                number = identity.group(2)
                ok = False
                for i, tok in enumerate(window_tokens):
                    if tok != number:
                        continue
                    before = window_tokens[max(0, i - 4):i]
                    after = window_tokens[i + 1:i + 9]
                    if all(_word_matches(w, set(before)) for w in left) and \
                            all(_word_matches(w, set(after)) for w in right):
                        ok = True
                        break
                if not ok:
                    continue
            window = tuple(lines[start:end + 1])
            steps = [DerivationStep(
                "anchored_paraphrase",
                "Every numeric/date value, proper anchor and content "
                "anchor of the claim occurs in this exact source window "
                "with matching qualifiers and no intervening numeric "
                "value; number words and month names were normalised "
                "deterministically.",
                window,
                value=", ".join(str(v) for v, _p in plain_nums) or None)]
            return _confirmed("anchored_paraphrase", steps)
    return None


# ------------------------------------------------------------- arithmetic
_CUES = [
    ("sum", ("sum", "total", "итого", "сумма", "всего")),
    ("difference", ("difference", "разница", "разность")),
    ("product", ("product", "произведение")),
    ("quotient", ("quotient", "ratio", "отношение", "частное")),
    ("average", ("average", "mean", "среднее")),
    ("percent_change", ("percent change", "percentage change",
                        "процентное изменение", "изменение в процентах")),
    ("percent_of", ("percent of", "процентов от", "% of")),
]


def _subject_anchors(claim: str, extra_generic=()) -> list[str]:
    # Mark-script/CJK subjects anchor beside a Latin proper name too:
    # "Alpha भाषा total ..." operands must carry both subjects.
    exotic = [w for w in _exotic_anchors(_norm(claim))
              if w not in extra_generic]
    proper = _proper_anchors(claim)
    if proper:
        return proper + [w for w in exotic if w not in proper]
    unit_words = set().union(*_UNIT_SYNONYMS)
    return [w for w in _WORD.findall(_norm(claim))
            if w not in _STOP and w not in _GENERIC
            and w not in _NUMBER_WORDS and w not in _MONTHS
            and w not in unit_words and w not in extra_generic
            and len(w) >= 4] + exotic


def _unit_adjacent(line_norm: str, value: Fraction, unit_groups) -> bool:
    """True when a number equal to value carries each claimed unit
    within a short window in the normalised line."""
    for match in _NUM_RE.finditer(line_norm):
        if _parse_number(match.group(1)) != value:
            continue
        window = line_norm[max(0, match.start() - 18):match.end() + 18]
        window_tokens = set(_TOKEN.findall(window))
        if all(window_tokens & group for group in unit_groups):
            return True
    return False


def _operand_dedupe_key(line_norm: str) -> str:
    """Identity of a stated fact for operand dedupe.

    Edge punctuation is presentation, not a second fact: the same
    "Alpha budget is 40 euros" with "." vs "!" vs quotes counted as
    two operands and recomputed 40+40=80 (2026-12-16).  Strip
    non-alphanumeric edges token by token and fold apostrophe/dash
    variants; internal punctuation and every word/number stay, so
    different subjects, numbers or units remain different facts.
    """
    folded = line_norm.translate({
        0x2019: "'", 0x2018: "'", 0x02BC: "'", 0x0060: "'",
        0x2013: "-", 0x2014: "-", 0x2212: "-",
    })
    tokens = []
    for token in folded.split(" "):
        start, end = 0, len(token)
        while start < end and not token[start].isalnum():
            start += 1
        while end > start and not token[end - 1].isalnum():
            end -= 1
        if end > start:
            tokens.append(token[start:end])
    return " ".join(tokens)


def _arithmetic(claim: str, lines: list[SourceLine]):
    norm = _norm(claim)
    cue = next((name for name, words in _CUES
                if any(re.search(r"(?<![a-zäöüßа-я])" + re.escape(w) + r"(?![a-zäöüßа-я])", norm) for w in words)), None)
    claim_nums = _numeric_values(claim)
    # One exact claimed value only: an earlier invented number, a
    # negation/bound/approximation, or an ambiguous 1,000 reading must
    # not ride along on a recomputed last number.
    if cue is None or len(claim_nums) != 1:
        return None
    if _claim_blocking(claim) or _has_ambiguous_number(claim) \
            or _has_nonplain_numeric_glyph(claim):
        return None
    claimed, claimed_pct = claim_nums[0]
    if claimed_pct != (cue in ("percent_change", "percent_of")):
        return None
    cue_words = {w for _name, words in _CUES for w in words}
    subjects = _subject_anchors(claim, cue_words)
    if not subjects:
        return None
    claim_tokens = set(_tokens(claim))
    unit_groups = [group for group in _UNIT_SYNONYMS
                   if claim_tokens & group and "%" not in group]
    # Operands must come from lines anchored to the claim's subject
    # (not merely sharing a unit word: Beta's reserve confirmed
    # Alpha's total through the shared word "euros") and carrying the
    # claimed unit where one is stated.
    operands: list[tuple[Fraction, SourceLine]] = []
    needles = [a[:5] for a in subjects]
    seen_lines: set[str] = set()
    for line in lines:
        line_norm = _norm(line.text)
        # The same line twice states one fact, not two operands:
        # a duplicated "Alpha budget is 40 euros" confirmed a total
        # of 80 by double-counting (2026-12-16).  The dedupe key
        # ignores edge punctuation, so "...euros." + "...euros!"
        # is still one fact, not two operands.
        dedupe_key = _operand_dedupe_key(line_norm)
        if dedupe_key in seen_lines:
            continue
        seen_lines.add(dedupe_key)
        if not any(needle in line_norm for needle in needles):
            continue
        toks = set(_tokens(line.text))
        if not any(_word_matches(w, toks) for w in subjects):
            continue
        # Subjects are alternatives, but an exotic subject beside a
        # Latin proper name is an additional required anchor, not
        # an alternative: Alpha-only lines must not supply operands
        # for "Alpha भाषा total ..." (2026-12-16).
        if not all(_word_matches(w, toks)
                   for w in _exotic_anchors(norm)):
            continue
        if any(not (toks & group) for group in unit_groups):
            continue
        if _has_ambiguous_number(line.text):
            continue
        # A qualified operand is not an exact operand: "not 10",
        # "more than 10" and "planned 10" recomputed as a plain 10
        # and confirmed the total (2026-12-16).
        if _operand_blocking(line.text) \
                or _has_nonplain_numeric_glyph(line.text):
            continue
        for value, pct in _numeric_values(line.text):
            if pct:
                continue
            # With a claimed unit, the operand number itself must
            # carry that unit nearby: a year beside a budget ("in
            # 2026 has a budget of 40 euros" confirmed 2066) and an
            # incidental unit mention ("10 km, shown on a miles
            # chart" confirmed 20 miles) are not operands in the
            # claimed unit (2026-12-16).
            if unit_groups and not _unit_adjacent(line_norm, value,
                                                  unit_groups):
                continue
            operands.append((value, line))
        if len(operands) >= 60:
            operands = operands[:60]
            break
    results: list[tuple[Fraction, tuple[SourceLine, ...], str]] = []
    # A claimed total must account for every anchored operand: a pair
    # subset (10+20) must not confirm "total 30" when a third anchored
    # part (40) makes the total 70.
    total_claim = cue == "sum" and bool(re.search(
        r"(?<![a-zäöüßа-я])(total|итог|итого|сумма|всего)(?![a-zäöüßа-я])", norm))
    # A mean likewise accounts for every anchored operand: scores
    # 10, 20, 60 confirmed "mean 15" from the (10+20)/2 subset
    # (2026-12-16).
    pair_operands = [] if (total_claim or cue == "average") \
        and len(operands) > 2 else operands
    for (a, la), (b, lb) in combinations(pair_operands, 2):
        cand = []
        if cue == "sum":
            cand.append((a + b, f"{a} + {b}"))
        elif cue == "difference":
            cand += [(a - b, f"{a} - {b}"), (b - a, f"{b} - {a}")]
        elif cue == "product":
            cand.append((a * b, f"{a} * {b}"))
        elif cue == "quotient" and b and a:
            cand += [(a / b, f"{a} / {b}"), (b / a, f"{b} / {a}")]
        elif cue == "average":
            cand.append(((a + b) / 2, f"({a} + {b}) / 2"))
        elif cue == "percent_change" and a and b:
            cand += [((b - a) / a * 100, f"({b} - {a}) / {a} * 100"),
                     ((a - b) / b * 100, f"({a} - {b}) / {b} * 100")]
        elif cue == "percent_of" and b and a:
            cand += [(a / b * 100, f"{a} / {b} * 100"),
                     (b / a * 100, f"{b} / {a} * 100")]
        for value, expr in cand:
            if value == claimed:
                results.append((value, (la, lb), expr))
    if cue == "sum" and 2 < len(operands) <= 12:
        total = sum(v for v, _l in operands)
        if total == claimed:
            results.append((total, tuple(l for _v, l in operands),
                            " + ".join(str(v) for v, _l in operands)))
    if cue == "average" and 2 < len(operands) <= 12:
        mean = sum(v for v, _l in operands) / len(operands)
        if mean == claimed:
            results.append((mean, tuple(l for _v, l in operands),
                            "(" + " + ".join(str(v) for v, _l in operands)
                            + f") / {len(operands)}"))
    if not results:
        return None
    # Ambiguous derivations (different operand sets) still confirm the
    # value, but the trace must name the one used; take the shortest.
    value, src, expr = min(results, key=lambda r: len(r[1]))
    steps = [DerivationStep(
        f"arithmetic_{cue}",
        f"Recomputed from exact operands in subject-anchored source "
        f"lines: {expr} = {value}.",
        tuple(dict.fromkeys(src)), value=str(value))]
    return _confirmed("arithmetic", steps, computed=str(value))


def _date_duration(claim: str, lines: list[SourceLine]):
    norm = _norm(claim)
    if not any(w in norm for w in ("days", "дней", "дня", "duration",
                                   "длительность", "between", "между")):
        return None
    if _claim_blocking(claim) or _has_ambiguous_number(claim) \
            or _has_nonplain_numeric_glyph(claim):
        return None
    claim_dates = [d for d in _dates(claim) if d[2]]
    date_parts = {Fraction(x) for d in claim_dates for x in d if x}
    claim_nums = [v for v, p in _numeric_values(claim)
                  if not p and v not in date_parts]
    if len(claim_nums) != 1:
        return None
    claimed = claim_nums[0]
    subjects = _subject_anchors(
        claim, ("days", "duration", "between", "дней", "дня",
                "длительность", "между"))
    dated: list[tuple[tuple[int, int, int], SourceLine]] = []
    for line in lines:
        if not any(ch.isdigit() for ch in line.text):
            continue
        # A qualified date is not an exact anchor ("starts not
        # 2027-01-01" still anchored the duration, 2026-12-16).
        if _operand_blocking(line.text) \
                or _has_nonplain_numeric_glyph(line.text):
            continue
        for d in _dates(line.text):
            if d[2]:
                dated.append((d, line))
        if len(dated) >= 40:
            dated = dated[:40]
            break
    for (d1, l1), (d2, l2) in combinations(dated, 2):
        if claim_dates:
            if sorted([d1, d2]) != sorted(claim_dates):
                continue
        elif subjects:
            # Both dates must belong to the claim's subject; a Beta/
            # Gamma pair confirmed an Alpha duration before.
            anchored = []
            for line in (l1, l2):
                toks = set(_tokens(line.text))
                anchored.append(
                    any(_word_matches(w, toks) for w in subjects)
                    and all(_word_matches(w, toks)
                            for w in _exotic_anchors(norm)))
            if not all(anchored):
                continue
        else:
            continue
        delta = abs((datetime(*d2) - datetime(*d1)).days)
        if Fraction(delta) == claimed:
            steps = [DerivationStep(
                "date_duration",
                f"Exact dates {d1} and {d2} differ by {delta} days.",
                (l1, l2), value=str(delta))]
            return _confirmed("date_duration", steps, computed=str(delta))
    return None


# ------------------------------------------------------- structured JSON
_TICK = re.compile(r"`([^`]*)`", re.S)
_ROW = re.compile(r"^\s*-\s*(\[.*\])\s*$")


def _strict_json(text: str):
    """JSON without duplicate keys (last-wins hid a contradictory
    first value) and without floats (112.0 == 112 type distortion)."""
    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate JSON key")
            obj[key] = value
        return obj

    def no_float(token):
        raise ValueError("float in structured claim")

    def no_constant(name):
        # NaN/Infinity bypass parse_float (they go through
        # parse_constant) and are not JSON at all: a structured claim
        # carrying one parsed to a float this parser promised to refuse
        # (probe 2026-12-17).
        raise ValueError("non-JSON constant in structured claim")

    return json.loads(text, object_pairs_hook=no_duplicates,
                      parse_float=no_float, parse_constant=no_constant)


_LABEL_SEGMENT = re.compile(
    r"^\s*(?:[-*]|\d+[.)])?\s*(?:\*\*(.+?)\*\*\s*:?)?\s*$", re.S)


def _claim_json_values(claim: str, labels):
    """JSON values of a claim that is exactly its labelled values.

    ``labels`` holds, per expected value, the bold labels that solver
    legitimately uses (from its tests/frozen answer format).  A label
    is allowlisted, never free text: any bold line used to pass the
    remainder check unchecked, so a substantive assertion without
    digits ("**Alpha is guilty and owes everything to Beta:**") rode
    along on a correct structured derivation and was confirmed
    (2026-12-16).  Each value may carry at most its own label, in
    order; extra label-only lines are extra text.  Unlabelled values
    stay accepted.
    """
    matches = list(_TICK.finditer(claim))
    if not matches or len(matches) > len(labels):
        return None
    segments = []
    pos = 0
    for match in matches:
        segments.append(claim[pos:match.start()])
        pos = match.end()
    if claim[pos:].strip():
        return None
    for segment, allowed in zip(segments, labels):
        m = _LABEL_SEGMENT.match(segment)
        if not m:
            return None
        if m.group(1) is not None:
            label = " ".join(m.group(1).split()).rstrip(":").strip()
            if label.casefold() not in {a.casefold() for a in allowed}:
                return None
    ticks = [match.group(1) for match in matches]
    values = []
    for tick in ticks:
        try:
            values.append(_strict_json(tick))
        except (ValueError, TypeError, RecursionError):
            return None
    return values


def _json_rows(lines: list[SourceLine]):
    """Every ``- [...]`` row, or None if any row is malformed.

    A row that fails strict parsing (float, duplicate key, truncated)
    used to be silently dropped, so the surviving rows confirmed a
    claim the dropped row contradicted (2026-12-16).  Callers must
    likewise abstain on a parsed row of the wrong shape instead of
    filtering it out.
    """
    rows = []
    for line in lines:
        m = _ROW.match(line.text)
        if not m and re.match(r"\s*-\s*[\[{]", line.text):
            return None  # row-shaped (truncated/object) but not a row
        if m:
            try:
                rows.append((_strict_json(m.group(1)), line))
            except (ValueError, RecursionError):
                return None
    return rows


def _frac_str(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else \
        f"{value.numerator}/{value.denominator}"


def _solve_numeric_pipeline(claim, lines, evidence_text):
    if evidence_text.count("exact scalar settlement begins at") != 1:
        return None
    m = re.search(r"begins at\s+([-+]?\d+(?:/\d+)?)", evidence_text)
    if not m:
        return None
    if len(m.group(1)) > 64:
        return None
    initial = _parse_number(m.group(1))
    rows = _json_rows(lines)
    if rows is None or any(
            not (_isinstance_safe(row, list) and len(row) == 2
                 and _isinstance_safe(row[0], str) and _isinstance_safe(row[1], str)
                 and len(row[1]) <= 64) for row, _line in rows):
        return None
    ops = rows
    if initial is None or not initial or not ops or len(ops) > 1000:
        return None

    def bounded(value: Fraction) -> bool:
        return (value.numerator.bit_length() <= 16384
                and value.denominator.bit_length() <= 16384)

    def apply(current, name, operand):
        if name == "add":
            return current + operand
        if name == "percent":
            return current * (1 + operand)
        if name == "scale":
            return current * operand
        if name == "cap":
            return min(current, operand)
        if name == "floor":
            return max(current, operand)
        if name == "divide":
            return current / operand if operand else None
        if name == "round":
            if not operand:
                return None
            return math.floor(current / operand + Fraction(1, 2)) * operand
        return None

    current, intermediates, steps = initial, [], []
    for (name, operand_text), line in ops:
        operand = _parse_number(operand_text)
        if operand is None:
            return None
        nxt = apply(current, name, operand)
        if nxt is None or not bounded(nxt):
            return None
        steps.append(DerivationStep(
            f"pipeline_{name}",
            f"{name}({operand_text}) on {_frac_str(current)} "
            f"gives {_frac_str(nxt)}.", (line,), _frac_str(nxt)))
        current = nxt
        intermediates.append(_frac_str(current))
    delayed = initial
    last_round = None
    for (name, operand_text), _line in ops:
        operand = _parse_number(operand_text)
        if name == "round":
            last_round = operand
            continue
        delayed = apply(delayed, name, operand)
        if delayed is None or not bounded(delayed):
            return None
    if last_round is not None:
        delayed = apply(delayed, "round", last_round)
        if delayed is None or not bounded(delayed):
            return None
    comparison = {
        "actual_final": _frac_str(current),
        "actual_minus_delayed": _frac_str(current - delayed),
        "actual_relative_change_percent":
            _frac_str((current - initial) / initial * 100),
        "delayed_round_final": _frac_str(delayed),
    }
    expected = [intermediates, comparison]
    if _claim_json_values(claim, (("Intermediate values",),
                                  ("Policy comparison",))) != expected:
        return None
    steps.append(DerivationStep(
        "pipeline_comparison",
        "Delayed-rounding counterfactual recomputed from the same exact "
        f"operation rows: {comparison}.",
        tuple(line for _row, line in ops), _frac_str(current)))
    return _confirmed("structured_numeric_pipeline", steps,
                      computed=_frac_str(current))


def _solve_route(claim, lines, evidence_text):
    if "Directed network with vertices" not in evidence_text:
        return None
    head = evidence_text.splitlines()[0] if evidence_text.splitlines() else ""
    vm = re.search(r"vertices\s+(\[[^]]*\])", head)
    sm = re.search(r"Source\s+(\w+),\s*target\s+(\w+)", head)
    cm = re.search(r"require checkpoints\s+(\[[^]]*\])\s+in "
                   r"(any order|the listed order), resource sum at most "
                   r"(\d+), and (?:avoid vertex\s+(\w+)|"
                   r"no additional forbidden vertex)", head)
    if not (vm and sm and cm):
        return None
    try:
        vertices = _strict_json(vm.group(1))
        checkpoints = _strict_json(cm.group(1))
    except ValueError:
        return None
    source, target = sm.group(1), sm.group(2)
    ordered = cm.group(2) == "the listed order"
    if len(cm.group(3)) > 12:
        return None
    resource_cap, avoid = int(cm.group(3)), cm.group(4)
    if (not _isinstance_safe(vertices, list) or not 2 <= len(vertices) <= 9
            or not all(_isinstance_safe(v, str) and v for v in vertices)
            or len(set(vertices)) != len(vertices)
            or source not in vertices or target not in vertices
            or source == target
            or not _isinstance_safe(checkpoints, list)
            or not all(_isinstance_safe(c, str) for c in checkpoints)
            or len(set(checkpoints)) != len(checkpoints)
            or not set(checkpoints) <= set(vertices)
            or (avoid is not None and avoid not in vertices)):
        return None
    rows = _json_rows(lines)
    if rows is None or any(
            not (_isinstance_safe(row, list) and len(row) == 4)
            for row, _line in rows):
        return None
    arcs = rows
    if not arcs or len(arcs) > 500:
        return None
    adjacency: dict[str, list] = {}
    for (tail, head_v, cost, resource), line in arcs:
        if (tail not in vertices or head_v not in vertices
                or type(cost) is not int or type(resource) is not int
                or not 0 <= cost <= 10**12
                or not 0 <= resource <= 10**12):
            return None
        # Parallel arcs multiply the enumeration: six copies of every
        # arc of a 9-vertex digraph (432 arcs, inside the 500 cap)
        # hung the background check past 25s (2026-12-16).  An arc
        # dominated on its own vertex pair (another arc no dearer
        # and no heavier) can never change either optimum: the same
        # vertex path through the dominating arc costs no more and
        # stays admissible whenever the dominated one was.  Keep
        # only the Pareto frontier per pair; a dearer-but-lighter
        # arc survives, since the resource cap may need it.
        peers = adjacency.setdefault(tail, [])
        if any(h == head_v and c <= cost and r <= resource
               for h, c, r, _l in peers):
            continue
        peers[:] = [p for p in peers
                    if not (p[0] == head_v and cost <= p[1]
                            and resource <= p[2])]
        peers.append((head_v, cost, resource, line))
    paths = []
    # Pareto frontiers can still be wide (cost up, resource down on
    # every hop), so the enumeration itself stays budgeted: past
    # the budget the solver abstains (UNKNOWN) instead of hanging
    # the background verification.  A plain 9-vertex digraph needs
    # ~20k expansions, well inside it.
    budget = [200_000]

    def walk(node, path, cost, resource, used_lines):
        budget[0] -= 1
        if budget[0] < 0:
            raise RecursionError("route enumeration budget")
        if node == target and len(path) > 1:
            paths.append((cost, resource, tuple(path), tuple(used_lines)))
            return
        for nxt, c, r, line in adjacency.get(node, []):
            if nxt not in path:
                walk(nxt, path + [nxt], cost + c, resource + r,
                     used_lines + [line])

    try:
        walk(source, [source], 0, 0, [])
    except RecursionError:
        return None

    def optimum(candidates):
        if not candidates:
            return {"cost": None, "paths": []}, []
        best = min(c for c, _r, _p, _l in candidates)
        chosen = sorted({">".join(p) for c, _r, p, _l in candidates
                         if c == best})
        used = [l for c, _r, _p, ls in candidates if c == best for l in ls]
        return {"cost": best, "paths": chosen}, used

    unconstrained, used_u = optimum(paths)

    def admissible(path, resource):
        if (avoid and avoid in path) or resource > resource_cap:
            return False
        if ordered:
            pos = [path.index(cp) if cp in path else -1
                   for cp in checkpoints]
            return all(p >= 0 for p in pos) and pos == sorted(pos)
        return all(cp in path for cp in checkpoints)

    constrained, used_c = optimum(
        [p for p in paths if admissible(p[2], p[1])])
    if _claim_json_values(claim, (("Unconstrained optimum",),
                                  ("Constrained optimum",))) != \
            [unconstrained, constrained]:
        return None
    all_lines = tuple(line for _row, line in arcs)
    steps = [
        DerivationStep(
            "route_enumeration",
            f"Enumerated all {len(paths)} vertex-simple {source}->{target} "
            f"paths over the exact listed arcs; unconstrained optimum "
            f"{unconstrained}.", all_lines, str(unconstrained["cost"])),
        DerivationStep(
            "route_constraints",
            f"Applied checkpoints {checkpoints} "
            f"({'listed order' if ordered else 'any order'}), resource "
            f"<= {resource_cap}, avoid {avoid}; constrained optimum "
            f"{constrained}.", all_lines, str(constrained["cost"])),
    ]
    return _confirmed("structured_route", steps,
                      computed=str(constrained["cost"]))


def _solve_offset_time(claim, lines, evidence_text):
    if "fictional timezone uses exactly these UTC periods" not in evidence_text:
        return None
    periods = []
    rows = _json_rows(lines)
    if rows is None:
        return None
    for row, line in rows:
        if not (_isinstance_safe(row, list) and len(row) == 3):
            return None
        if True:
            if (not _isinstance_safe(row[0], str)
                    or not _isinstance_safe(row[1], str)
                    or type(row[2]) is not int
                    or not -24 * 60 <= row[2] <= 24 * 60):
                return None
            try:
                start = datetime.strptime(row[0], "%Y-%m-%dT%H:%MZ")
                end = datetime.strptime(row[1], "%Y-%m-%dT%H:%MZ")
            except ValueError:
                return None
            if start >= end:
                return None
            periods.append((start, end, row[2], line))
    if len(periods) > 128:
        return None
    readings = {}
    reading_lines = {}
    for line in lines:
        m = re.match(r"\s*-\s*(L\d+):\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2})",
                     line.text)
        if not m and re.match(r"\s*-\s*L\d+\s*:", line.text):
            return None  # reading-shaped line with no valid time
        if m:
            if m.group(1) in readings:
                return None  # duplicate reading silently overwrote
            try:
                readings[m.group(1)] = datetime.strptime(
                    m.group(2), "%Y-%m-%dT%H:%M")
            except ValueError:
                return None
            reading_lines[m.group(1)] = line
    if len(readings) > 128:
        return None
    if len(re.findall(r"Compare\s+L\d+\s+\(first\)", evidence_text)) != 1:
        return None
    pair = re.search(r"Compare\s+(L\d+)\s+\(first\)\s+and\s+(L\d+)\s+\(second\)",
                     evidence_text)
    if (not periods or not readings or not pair
            or pair.group(1) == pair.group(2)
            or pair.group(1) not in readings
            or pair.group(2) not in readings):
        return None
    candidates: dict[str, list[datetime]] = {}
    for name, local in readings.items():
        found = []
        for start, end, offset, _line in periods:
            utc = local - timedelta(minutes=offset)
            if start <= utc < end:
                found.append(utc)
        candidates[name] = sorted(found)
    first, second = pair.group(1), pair.group(2)
    signed = sorted({int((b - a).total_seconds() // 60)
                     for a in candidates.get(first, [])
                     for b in candidates.get(second, [])})
    if not signed:
        order = "no valid pair"
    elif all(v > 0 for v in signed):
        order = "first strictly earlier"
    elif all(v < 0 for v in signed):
        order = "first strictly later"
    elif signed == [0]:
        order = "simultaneous"
    else:
        order = "no unique strict order"
    expected = [
        {name: [dt.strftime("%Y-%m-%dT%H:%MZ") for dt in candidates[name]]
         for name in sorted(candidates)},
        {"order": order, "signed_minutes": signed},
    ]
    if _claim_json_values(claim, (("UTC candidates",),
                                  ("Elapsed possibilities",))) != expected:
        return None
    src = tuple([p[3] for p in periods] +
                [reading_lines[n] for n in sorted(reading_lines)])
    steps = [DerivationStep(
        "offset_candidates",
        "Each local reading was inverted through every exact UTC period "
        f"(local = UTC + offset): {expected[0]}; pair {first}->{second} "
        f"gives signed minutes {signed} ({order}).", src,
        value=str(signed))]
    return _confirmed("structured_offset_time", steps, computed=str(signed))


# Boolean assertions: recursive descent over NOT/AND/OR/XOR/IMPLIES/IFF,
# COUNT[...] comparisons and variables.  No eval.
_BOOL_TOKEN = re.compile(
    r"COUNT|NOT|AND|OR|XOR|IMPLIES|IFF|>=|<=|=|\(|\)|\[|\]|,|\d+|[A-Z]")


class _BoolParser:
    def __init__(self, text, variables):
        if len(text) > 2000:
            raise ValueError("assertion too large")
        # findall alone silently dropped garbage ("A $ AND B" parsed
        # as A AND B); every non-space character must be a token.
        if _BOOL_TOKEN.sub("", text).strip():
            raise ValueError("garbage in assertion")
        self.tokens = _BOOL_TOKEN.findall(text)
        if len(self.tokens) > 512:
            raise ValueError("assertion too complex")
        self.pos = 0
        self.variables = variables

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, token=None):
        current = self.peek()
        if token is not None and current != token:
            raise ValueError(f"expected {token}, got {current}")
        self.pos += 1
        return current

    def parse(self):
        node = self.iff()
        if self.pos != len(self.tokens):
            raise ValueError("trailing tokens")
        return node

    def iff(self):
        node = self.implies()
        while self.peek() == "IFF":
            self.take()
            node = ("iff", node, self.implies())
        return node

    def implies(self):
        node = self.or_()
        if self.peek() == "IMPLIES":
            self.take()
            node = ("implies", node, self.implies())
        return node

    def or_(self):
        node = self.xor()
        while self.peek() == "OR":
            self.take()
            node = ("or", node, self.xor())
        return node

    def xor(self):
        node = self.and_()
        while self.peek() == "XOR":
            self.take()
            node = ("xor", node, self.and_())
        return node

    def and_(self):
        node = self.unary()
        while self.peek() == "AND":
            self.take()
            node = ("and", node, self.unary())
        return node

    def unary(self):
        if self.peek() == "NOT":
            self.take()
            return ("not", self.unary())
        return self.atom()

    def atom(self):
        token = self.peek()
        if token == "(":
            self.take()
            node = self.iff()
            self.take(")")
            return node
        if token == "COUNT":
            self.take()
            self.take("[")
            items = [self.iff()]
            while self.peek() == ",":
                self.take()
                items.append(self.iff())
            self.take("]")
            op = self.take()
            if op not in ("=", ">=", "<="):
                raise ValueError("bad COUNT comparison")
            number = self.take()
            if number is None or not number.isdigit() or len(number) > 4:
                raise ValueError("bad COUNT value")
            return ("count", op, items, int(number))
        if token in self.variables:
            self.take()
            return ("var", token)
        raise ValueError(f"unexpected token {token}")


def _bool_eval(node, assignment) -> bool:
    kind = node[0]
    if kind == "var":
        return bool(assignment[node[1]])
    if kind == "not":
        return not _bool_eval(node[1], assignment)
    if kind == "and":
        return _bool_eval(node[1], assignment) and _bool_eval(node[2], assignment)
    if kind == "or":
        return _bool_eval(node[1], assignment) or _bool_eval(node[2], assignment)
    if kind == "xor":
        return _bool_eval(node[1], assignment) != _bool_eval(node[2], assignment)
    if kind == "implies":
        return not _bool_eval(node[1], assignment) or _bool_eval(node[2], assignment)
    if kind == "iff":
        return _bool_eval(node[1], assignment) == _bool_eval(node[2], assignment)
    if kind == "count":
        total = sum(_bool_eval(item, assignment) for item in node[2])
        return {"=": total == node[3], ">=": total >= node[3],
                "<=": total <= node[3]}[node[1]]
    raise ValueError(kind)


def _solve_boolean(claim, lines, evidence_text):
    if evidence_text.count("Boolean variables") != 1:
        return None
    vm = re.search(r"Boolean variables\s+(\[[^]]*\])", evidence_text)
    if not vm:
        return None
    try:
        variables = _strict_json(vm.group(1))
    except ValueError:
        return None
    if (not _isinstance_safe(variables, list) or not 1 <= len(variables) <= 8
            or not all(_isinstance_safe(v, str) and len(v) == 1
                       and "A" <= v <= "Z" for v in variables)
            or len(set(variables)) != len(variables)):
        return None
    assertions = []
    seen_names = set()
    for line in lines:
        m = re.match(r"\s*-\s*(S\d+):\s*(.+)$", line.text)
        if not m and re.match(r"\s*-\s*[A-Z]\d+\b", line.text):
            return None  # assertion-shaped line that is not S<id>: ...
        if m:
            if m.group(1) in seen_names:
                return None
            seen_names.add(m.group(1))
            try:
                assertions.append((m.group(1),
                                   _BoolParser(m.group(2), variables).parse(),
                                   line))
            except (ValueError, RecursionError):
                return None
    if not assertions or len(assertions) > 12:
        return None
    assignments = [
        dict(zip(variables, bits))
        for bits in __import__("itertools").product((0, 1), repeat=len(variables))]

    def satisfiable(subset) -> bool:
        return any(all(_bool_eval(node, a) for _name, node, _l in subset)
                   for a in assignments)

    consistent = satisfiable(assertions)
    minimal = []
    for size in range(1, len(assertions) + 1):
        for subset in combinations(assertions, size):
            if satisfiable(subset):
                continue
            if all(satisfiable([x for x in subset if x is not item])
                   for item in subset):
                minimal.append(sorted(name for name, _n, _l in subset))
    minimal.sort(key=lambda x: (len(x), x))
    repairs = []
    for size in range(0, len(assertions) + 1):
        for removed in combinations(assertions, size):
            kept = [a for a in assertions if a not in removed]
            if satisfiable(kept):
                repairs.append(sorted(name for name, _n, _l in removed))
        if repairs:
            minimum = size
            break
    expected = [
        {"consistent": consistent,
         "minimal_inconsistent_subsets": minimal},
        {"all_minimum_repairs": sorted(repairs),
         "minimum_removed": minimum},
    ]
    if _claim_json_values(
            claim, (("Consistency", "Minimal inconsistent subsets"),
                    ("Repairs", "Minimum repairs"))) != expected:
        return None
    src = tuple(line for _name, _node, line in assertions)
    steps = [DerivationStep(
        "boolean_enumeration",
        f"Enumerated all {len(assignments)} assignments over {variables} "
        f"against the exact assertion rows; consistent={consistent}, "
        f"minimal inconsistent subsets={minimal}, minimum repairs="
        f"{sorted(repairs)}.", src, value=str(minimum))]
    return _confirmed("structured_boolean", steps, computed=str(minimum))


_STRUCTURED = (_solve_numeric_pipeline, _solve_route,
               _solve_offset_time, _solve_boolean)


def verify_with_derivation(claim, evidence) -> DerivationResult:
    """Confirm only with a complete trace to exact evidence lines."""
    claim = _plain_str(claim, _MAX_CLAIM_CHARS)
    if claim is None or not claim.strip():
        return _unknown("claim missing or too large")
    lines = _lines(evidence)
    if lines is None or not any(line.text.strip() for line in lines):
        return _unknown("evidence missing or too large")
    evidence_text = "\n".join(line.text for line in lines)

    literal_status = "unknown"
    try:
        status, snippets, _ = verify_against_evidence(claim, evidence_text)
        literal_status = status.value
        if status is AnswerStatus.CONFIRMED and snippets:
            matched: list[SourceLine] = []
            complete = True
            norm_lines = [_norm(line.text) for line in lines]
            for snippet in snippets:
                # Literal snippets are "claim ← exact evidence line".
                # Every snippet must map to exactly one full evidence
                # line: a substring hit on the first of several lines,
                # or a silently unmapped snippet, is not an exact trace.
                if not _isinstance_safe(snippet, str) or "←" not in snippet:
                    complete = False
                    break
                norm_snippet = _norm(snippet.split("←", 1)[1].strip())
                hits = [line for line, norm_line
                        in zip(lines, norm_lines)
                        if norm_snippet and norm_snippet == norm_line]
                if len(hits) != 1:
                    complete = False
                    break
                if hits[0] not in matched:
                    matched.append(hits[0])
            # A derivation-cue claim ("total", "mean", "ratio") is
            # not literally stated by a part line carrying the same
            # number: "Alpha total is 2" confirmed on the reserve
            # line alone (2026-12-16).  Literal acceptance needs a
            # matched line stating the cue itself; otherwise the
            # arithmetic layer must recompute it.
            claim_norm = _norm(claim)
            cue_words = next(
                (words for _name, words in _CUES
                 if any(re.search(
                     r"(?<![a-zäöüßа-я])" + re.escape(w)
                     + r"(?![a-zäöüßа-я])", claim_norm) for w in words)),
                None)
            if complete and matched and cue_words is not None and not any(
                    re.search(r"(?<![a-zäöüßа-я])" + re.escape(w)
                              + r"(?![a-zäöüßа-я])", _norm(line.text))
                    for line in matched for w in cue_words):
                complete = False
            # A bound/modal/negated matched line is not the plain
            # claim (and a bound claim is not the plain line): the
            # literal layer confirmed "40 euros" on mindestens/
            # höchstens/capped lines it has no bound word for, so
            # the derivation trace must not inherit that acceptance
            # (2026-12-16).  Plan/reported/outdated join the guard:
            # an Mn-split "pl<U+0301>anned" / "r<U+0301>eportedly" /
            # "f<U+0301>ormerly" hid those labels from the literal
            # layer while the signature now sees them.  The same
            # label on both sides is fine; movement poles
            # ("rose to 100") are not guarded here.
            if complete and matched:
                guard = ({"neg", "possible", "plan", "future",
                          "indicative", "reported",
                          "outdated", "bound_gt", "bound_lt",
                          "bound_max", "bound_min", "bound_up_to",
                          "bound_ne", "approx"}
                         | _INEXACT_OPERAND_LABELS)
                claim_labels = _qualifier_signature(claim) & guard
                line_labels = set()
                for line in matched:
                    line_labels |= _qualifier_signature(line.text) & guard
                if claim_labels != line_labels:
                    complete = False
            # The literal layer drops sign/percent/slash glyph twins
            # around digits ("5‰" confirmed a bare 5, "1⁄2" both
            # ends), so its acceptance is inherited only when the
            # identical glyph tokens stand on both sides
            # (2026-12-16).
            if complete and matched:
                line_signature = tuple(sorted(
                    token for line in matched
                    for token in _nonplain_glyph_signature(line.text)))
                if _nonplain_glyph_signature(claim) != line_signature:
                    complete = False
            # The literal layer's tokeniser likewise drops a whole
            # mark-script/CJK subject ("Alpha भाषा has 100 users"
            # confirmed on the Alpha line alone), so its acceptance
            # is inherited only when every exotic anchor of the
            # claim stands in the matched lines (2026-12-16).
            if complete and matched:
                exotic = _exotic_anchors(claim_norm)
                if exotic:
                    matched_toks = set()
                    for line in matched:
                        matched_toks.update(_tokens(line.text))
                    if not all(_word_matches(w, matched_toks)
                               for w in exotic):
                        complete = False
            if complete and matched:
                return _confirmed(
                    "literal", [DerivationStep(
                        "literal_exact",
                        "Literal verifier confirmed every exact claim; "
                        "snippets map to these exact source lines.",
                        tuple(matched))],
                    literal_status=literal_status)
    except ValueError:
        literal_status = "unknown"
    except Exception:
        return _unknown("literal verifier error", literal_status)

    for solver in _STRUCTURED:
        try:
            result = solver(claim, lines, evidence_text)
        except Exception:
            result = None
        if result is not None:
            result = DerivationResult(
                status=result.status, steps=result.steps,
                source_lines=result.source_lines,
                computed_value=result.computed_value,
                literal_status=literal_status, method=result.method)
            return result
    # Arithmetic/paraphrase confirm one claim, not one leaf of a
    # compound JSON answer: ignoring the other values false-confirmed
    # distorted structured claims on the frozen 3,150 set.
    if "`" in claim or "{" in claim or "[" in claim:
        return _unknown(
            "compound claim needs a complete structured derivation",
            literal_status)
    for attempt in (_arithmetic, _date_duration, _paraphrase):
        try:
            result = attempt(claim, lines)
        except Exception:
            result = None
        if result is not None:
            return DerivationResult(
                status=result.status, steps=result.steps,
                source_lines=result.source_lines,
                computed_value=result.computed_value,
                literal_status=literal_status, method=result.method)
    return _unknown(
        "no complete derivation traces to exact source lines",
        literal_status)
