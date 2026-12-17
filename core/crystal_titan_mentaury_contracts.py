"""Point contracts borrowed as tools, not foundations (sandbox only).

Crystal: span+hash provenance. Titan: planner budget with VoI gate.
Mentaury-Soul: EPR active doubt. Pure, fail-closed, no I/O, no runtime wiring.

Hardening (2026-12-17): provenance hash binds source_id (relabel fails
verify), dataclasses validate on direct construction (deserialized
objects cannot smuggle negative spans / out-of-range belief), invisible-
only text (ZWSP/BOM/marks) is not an identity, EPR evidence balance is
overflow-safe, planner rejects duplicate names and non-step input with
ValueError instead of leaking TypeError/AttributeError. Exact-type
fields, identity strings refuse Cc/Cf (ZWSP twins, NUL), hostile
steps iterable and __new__ forgeries fail closed, contracts final.
Subclass refusal renders the name via safe_type_name: a dynamic
subclass name with a newline forged a log record and a metaclass
__name__ descriptor raising KeyboardInterrupt leaked its secret
verbatim through all three contracts (probed 2026-12-17, 6/6).

Planted-globals hardening (2026-12-17): every registry/helper/class the
contracts consult internally is an import-time sealed reference
(_SEALED_*), so reassigning module globals (_HEX64, hashlib, math,
unicodedata, safe_type_name, _text, _num, _bound_source_hash, the
contract classes) or mutating shared-module attributes
(hashlib.sha256, math.isfinite, unicodedata.category) attests nothing,
leaks nothing, and refuses no honest path (probe HOLES=34/42 pre-fix).
PlanStep.voi / ActiveDoubt.needs_check revalidate fields, so a
__new__ forgery with hostile/invalid fields fails closed instead of
leaking BaseException or attesting calm/inf; the planner computes VoI
itself from validated fields, never through the voi property, and
revalidates via the sealed __post_init__ function object.
"""
from __future__ import annotations
import hashlib, math, re, unicodedata
from dataclasses import dataclass

from core.text_utils import safe_type_name

__all__ = ["SpanProvenance", "make_span_provenance", "PlanStep",
           "plan_with_budget", "ActiveDoubt", "epr_active_doubt"]

_HEX64 = re.compile(r"^[0-9a-f]{64}$")

# Sealed import-time references: internal code consults only these, so
# planted module globals / mutated shared-module attributes are inert.
_SEALED_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SEALED_CATEGORY = unicodedata.category
_SEALED_SHA256 = hashlib.sha256
_SEALED_ISFINITE = math.isfinite
_SEALED_ISINF = math.isinf
_SEALED_INF = float(math.inf)
_SEALED_SAFE_TYPE_NAME = safe_type_name

def _text(v, name, identity=False):
    # Exact type: a str subclass can raise BaseException from __iter__/
    # encode, escaping the fail-closed ValueError surface with its message.
    if type(v) is not str:
        raise ValueError(f"{name} required")
    try:
        v.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{name} not encodable") from None
    # A visible character (letter/number/punctuation/symbol) must exist:
    # whitespace-, format- (ZWSP/BOM) or mark-only strings are invisible
    # twins, not identities or claims.
    if not any(_SEALED_CATEGORY(ch)[0] in "LNPS" for ch in v):
        raise ValueError(f"{name} required")
    if identity:
        # Identities (source_id, step name) refuse control/format chars
        # anywhere: "doc" vs "doc<ZWSP>" are distinct keys that render
        # identical, and NUL would blur the bound-hash separator.
        if any(_SEALED_CATEGORY(ch) in ("Cc", "Cf") for ch in v):
            raise ValueError(f"{name} required")
    elif any(_SEALED_CATEGORY(ch) == "Cc" and ch not in "\n\t\r"
             for ch in v):
        raise ValueError(f"{name} required")
    return v

def _num(v, name, lo=0.0, hi=None):
    # Exact type by identity, never tuple containment: `type(v) in
    # (int, float)` consults a hostile metaclass __eq__ and leaked
    # KeyboardInterrupt+secret (2026-12-17 probe). int/float subclasses
    # can raise BaseException from __float__/comparisons; bool is
    # excluded by the exact check.
    if type(v) is not int and type(v) is not float:
        raise ValueError(name)
    try:
        v = float(v)
    except OverflowError:
        raise ValueError(name) from None
    if not _SEALED_ISFINITE(v) or v < lo or (hi is not None and v > hi):
        raise ValueError(name)
    return v

def _bound_source_hash(source_id: str, source: str) -> str:
    return _SEALED_SHA256(
        source_id.encode("utf-8") + b"\x00" + source.encode("utf-8")
    ).hexdigest()

def _validate_plan_fields(name, cost, value, uncertainty):
    _SEALED_TEXT(name, "name", identity=True)
    _SEALED_NUM(cost, "cost"); _SEALED_NUM(value, "value")
    _SEALED_NUM(uncertainty, "uncertainty", hi=1.0)
    if cost == 0 and value == 0:
        raise ValueError("empty step")

def _validate_doubt_fields(claim, belief, doubt, falsifier, next_check):
    _SEALED_TEXT(claim, "claim"); _SEALED_TEXT(falsifier, "falsifier")
    _SEALED_TEXT(next_check, "next_check")
    _SEALED_NUM(belief, "belief", hi=1.0); _SEALED_NUM(doubt, "doubt", hi=1.0)

def _plan_voi(cost, value, uncertainty) -> float:
    # Expected value of resolving uncertainty, per cost. Fields are
    # already validated exact numbers at every call site.
    return value * uncertainty / cost if cost else _SEALED_INF

_SEALED_TEXT = _text
_SEALED_NUM = _num
_SEALED_BOUND_SOURCE_HASH = _bound_source_hash
_SEALED_VALIDATE_PLAN_FIELDS = _validate_plan_fields
_SEALED_VALIDATE_DOUBT_FIELDS = _validate_doubt_fields
_SEALED_PLAN_VOI = _plan_voi


@dataclass(frozen=True)
class SpanProvenance:
    source_id: str; start: int; end: int; quote: str
    source_sha256: str; span_sha256: str

    def __init_subclass__(cls, **kwargs):
        # Not subclassable: a property override would turn field reads
        # into caller code and break exact-type checks at use sites.
        raise TypeError(
            f"{_SEALED_SAFE_TYPE_NAME(cls)} contract is not subclassable")

    def __post_init__(self):
        _SEALED_TEXT(self.source_id, "source_id", identity=True)
        if any(type(x) is not int for x in (self.start, self.end)):
            raise ValueError("span bounds")
        if not (0 <= self.start < self.end):
            raise ValueError("span bounds")
        if type(self.quote) is not str or not self.quote:
            raise ValueError("quote required")
        try:
            quote_bytes = self.quote.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("quote not encodable") from None
        if len(self.quote) != self.end - self.start:
            raise ValueError("span bounds")
        # Exact type for both hashes, checked before any ==/regex: a str
        # subclass is caller code — AlwaysEq source_sha256 made verify()
        # accept a relabelled source_id, BoomEq leaked KeyboardInterrupt.
        # fullmatch, not match+$: $ also matches before a trailing "\n".
        if type(self.source_sha256) is not str \
                or not _SEALED_HEX64.fullmatch(self.source_sha256):
            raise ValueError("source_sha256")
        if type(self.span_sha256) is not str:
            raise ValueError("span_sha256")
        if _SEALED_SHA256(quote_bytes).hexdigest() != self.span_sha256:
            raise ValueError("span_sha256")

    def verify(self, source: str) -> bool:
        if type(self) is not _SEALED_SPAN_PROVENANCE:
            return False
        try:
            _SEALED_SPAN_POST_INIT(self)  # __new__ forgery re-check
            _SEALED_TEXT(source, "source")
            return (
                _SEALED_BOUND_SOURCE_HASH(self.source_id, source)
                    == self.source_sha256
                and source[self.start:self.end] == self.quote
                and _SEALED_SHA256(self.quote.encode("utf-8")).hexdigest()
                    == self.span_sha256)
        except (ValueError, UnicodeEncodeError, AttributeError, TypeError):
            return False

def make_span_provenance(source_id: str, source: str, start: int, end: int) -> SpanProvenance:
    _SEALED_TEXT(source_id, "source_id", identity=True)
    _SEALED_TEXT(source, "source")
    if any(type(x) is not int for x in (start, end)):
        raise ValueError("span bounds")
    if not (0 <= start < end <= len(source)):
        raise ValueError("span bounds")
    quote = source[start:end]
    return _SEALED_SPAN_PROVENANCE(source_id, start, end, quote,
        _SEALED_BOUND_SOURCE_HASH(source_id, source),
        _SEALED_SHA256(quote.encode("utf-8")).hexdigest())

@dataclass(frozen=True)
class PlanStep:
    name: str; cost: float; value: float; uncertainty: float  # 0..1

    def __init_subclass__(cls, **kwargs):
        # Not subclassable: a property override would turn field reads
        # into caller code and break exact-type checks at use sites.
        raise TypeError(
            f"{_SEALED_SAFE_TYPE_NAME(cls)} contract is not subclassable")

    def __post_init__(self):
        _SEALED_VALIDATE_PLAN_FIELDS(
            self.name, self.cost, self.value, self.uncertainty)

    @property
    def voi(self) -> float:  # expected value of resolving uncertainty, per cost
        # Revalidate: a __new__ forgery bypasses __post_init__, and
        # hostile/invalid fields must fail closed clean here too, not
        # leak BaseException or attest inf for an empty step.
        try:
            name, cost, value, uncertainty = (
                self.name, self.cost, self.value, self.uncertainty)
        except AttributeError:
            raise ValueError("steps") from None
        _SEALED_VALIDATE_PLAN_FIELDS(name, cost, value, uncertainty)
        return _SEALED_PLAN_VOI(cost, value, uncertainty)

def plan_with_budget(steps, budget, min_voi=0.0):
    """Greedy VoI/cost planner. Returns (selected, spent, skipped). Fail-closed."""
    budget = _SEALED_NUM(budget, "budget")
    min_voi = _SEALED_NUM(min_voi, "min_voi")
    # Classify by real type, never isinstance: isinstance consults
    # __class__, so a hostile property raising KeyboardInterrupt/
    # SystemExit/custom BaseException escaped verbatim with its secret
    # before the guarded list() below (2026-12-17 probe: 4/15).
    # issubclass(type(...)) keeps real str/bytes/dict subclasses
    # rejected; a hostile or spoofed __class__ (not the real type)
    # fails closed instead of planning through a forged identity.
    if steps is None:
        raise ValueError("steps")
    try:
        declared = steps.__class__
    except BaseException:
        raise ValueError("steps") from None
    if declared is not type(steps) \
            or issubclass(type(steps), (str, bytes, dict)):
        raise ValueError("steps")
    try:
        items = list(steps)
    except BaseException:
        # Sync caller-code surface (hostile __iter__/__next__): fail
        # closed clean, never leak a forged BaseException message.
        raise ValueError("steps") from None
    names = set()
    for s in items:
        if type(s) is not _SEALED_PLAN_STEP:
            raise ValueError("steps")
        try:
            # Revalidate via the sealed function object: an
            # object.__new__ forgery bypasses __post_init__ (zero-cost/
            # inflated-uncertainty steps must not plan), and a planted
            # PlanStep.__post_init__ class attribute attests nothing.
            _SEALED_PLAN_POST_INIT(s)
        except (AttributeError, TypeError):
            raise ValueError("steps") from None
        if s.name in names:
            raise ValueError("duplicate step name")
        names.add(s.name)
    selected = []; skipped = []; spent = 0.0
    # VoI computed from validated fields, never through the voi
    # property: a planted PlanStep.voi must not reorder the plan.
    for s in sorted(items, key=lambda x: (
            -_SEALED_PLAN_VOI(x.cost, x.value, x.uncertainty), x.name)):
        voi = _SEALED_PLAN_VOI(s.cost, s.value, s.uncertainty)
        if voi < min_voi or spent + s.cost > budget:
            skipped.append(s)
        else:
            selected.append(s); spent += s.cost
    return tuple(selected), spent, tuple(skipped)

@dataclass(frozen=True)
class ActiveDoubt:
    claim: str; belief: float; doubt: float; falsifier: str; next_check: str

    def __init_subclass__(cls, **kwargs):
        # Not subclassable: a property override would turn field reads
        # into caller code and break exact-type checks at use sites.
        raise TypeError(
            f"{_SEALED_SAFE_TYPE_NAME(cls)} contract is not subclassable")

    def __post_init__(self):
        _SEALED_VALIDATE_DOUBT_FIELDS(
            self.claim, self.belief, self.doubt,
            self.falsifier, self.next_check)

    @property
    def needs_check(self) -> bool:
        # Revalidate: a __new__ forgery with hostile/invalid fields
        # must fail closed clean, not leak BaseException or attest
        # calm for out-of-range belief/doubt.
        try:
            claim, belief, doubt, falsifier, next_check = (
                self.claim, self.belief, self.doubt,
                self.falsifier, self.next_check)
        except AttributeError:
            raise ValueError("doubt") from None
        _SEALED_VALIDATE_DOUBT_FIELDS(
            claim, belief, doubt, falsifier, next_check)
        return doubt >= 0.5 or belief < 0.5

def epr_active_doubt(claim, supporting, contradicting, falsifier, next_check):
    """EPR: belief from evidence balance; doubt stays explicit, never hidden."""
    _SEALED_TEXT(claim, "claim"); _SEALED_TEXT(falsifier, "falsifier")
    _SEALED_TEXT(next_check, "next_check")
    sup = _SEALED_NUM(supporting, "supporting")
    con = _SEALED_NUM(contradicting, "contradicting")
    total = sup + con  # may overflow to inf for huge finite inputs
    if total == 0:
        belief, doubt = 0.5, 1.0
    else:
        scale = max(sup, con)  # overflow-safe balance
        belief = (sup / scale) / ((sup / scale) + (con / scale))
        thin = 0.0 if _SEALED_ISINF(total) else 1.0 / (1.0 + total)
        balance = 1.0 - abs(belief - 0.5) * 2
        doubt = max(thin, balance * 0.8)
    return _SEALED_ACTIVE_DOUBT(claim, round(belief, 6),
                                round(min(doubt, 1.0), 6),
                                falsifier, next_check)

# Sealed class/function references, bound after the contracts exist;
# internal call sites above consult only these at call time.
_SEALED_SPAN_PROVENANCE = SpanProvenance
_SEALED_PLAN_STEP = PlanStep
_SEALED_ACTIVE_DOUBT = ActiveDoubt
_SEALED_SPAN_POST_INIT = SpanProvenance.__post_init__
_SEALED_PLAN_POST_INIT = PlanStep.__post_init__
