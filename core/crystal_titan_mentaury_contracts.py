"""Point contracts borrowed as tools, not foundations (sandbox only).

Crystal: span+hash provenance. Titan: planner budget with VoI gate.
Mentaury-Soul: EPR active doubt. Pure, fail-closed, no I/O, no runtime wiring.

Hardening (2026-12-17): provenance hash binds source_id (relabel fails
verify), dataclasses validate on direct construction (deserialized
objects cannot smuggle negative spans / out-of-range belief), invisible-
only text (ZWSP/BOM/marks) is not an identity, EPR evidence balance is
overflow-safe, planner rejects duplicate names and non-step input with
ValueError instead of leaking TypeError/AttributeError.
"""
from __future__ import annotations
import hashlib, math, re, unicodedata
from dataclasses import dataclass

__all__ = ["SpanProvenance", "make_span_provenance", "PlanStep",
           "plan_with_budget", "ActiveDoubt", "epr_active_doubt"]

_HEX64 = re.compile(r"^[0-9a-f]{64}$")

def _text(v, name):
    if not isinstance(v, str):
        raise ValueError(f"{name} required")
    try:
        v.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{name} not encodable") from None
    # A visible character (letter/number/punctuation/symbol) must exist:
    # whitespace-, format- (ZWSP/BOM) or mark-only strings are invisible
    # twins, not identities or claims.
    if not any(unicodedata.category(ch)[0] in "LNPS" for ch in v):
        raise ValueError(f"{name} required")
    return v

def _num(v, name, lo=0.0, hi=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(name)
    try:
        v = float(v)
    except OverflowError:
        raise ValueError(name) from None
    if not math.isfinite(v) or v < lo or (hi is not None and v > hi):
        raise ValueError(name)
    return v

def _bound_source_hash(source_id: str, source: str) -> str:
    return hashlib.sha256(
        source_id.encode("utf-8") + b"\x00" + source.encode("utf-8")
    ).hexdigest()

@dataclass(frozen=True)
class SpanProvenance:
    source_id: str; start: int; end: int; quote: str
    source_sha256: str; span_sha256: str

    def __post_init__(self):
        _text(self.source_id, "source_id")
        if any(isinstance(x, bool) or not isinstance(x, int)
               for x in (self.start, self.end)):
            raise ValueError("span bounds")
        if not (0 <= self.start < self.end):
            raise ValueError("span bounds")
        if not isinstance(self.quote, str) or not self.quote:
            raise ValueError("quote required")
        try:
            quote_bytes = self.quote.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("quote not encodable") from None
        if len(self.quote) != self.end - self.start:
            raise ValueError("span bounds")
        if not (isinstance(self.source_sha256, str)
                and _HEX64.match(self.source_sha256)):
            raise ValueError("source_sha256")
        if hashlib.sha256(quote_bytes).hexdigest() != self.span_sha256:
            raise ValueError("span_sha256")

    def verify(self, source: str) -> bool:
        try:
            _text(source, "source")
            return (
                _bound_source_hash(self.source_id, source) == self.source_sha256
                and source[self.start:self.end] == self.quote
                and hashlib.sha256(self.quote.encode("utf-8")).hexdigest()
                    == self.span_sha256)
        except (ValueError, UnicodeEncodeError):
            return False

def make_span_provenance(source_id: str, source: str, start: int, end: int) -> SpanProvenance:
    _text(source_id, "source_id"); _text(source, "source")
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (start, end)):
        raise ValueError("span bounds")
    if not (0 <= start < end <= len(source)):
        raise ValueError("span bounds")
    quote = source[start:end]
    return SpanProvenance(source_id, start, end, quote,
        _bound_source_hash(source_id, source),
        hashlib.sha256(quote.encode("utf-8")).hexdigest())

@dataclass(frozen=True)
class PlanStep:
    name: str; cost: float; value: float; uncertainty: float  # 0..1

    def __post_init__(self):
        _text(self.name, "name")
        _num(self.cost, "cost"); _num(self.value, "value")
        _num(self.uncertainty, "uncertainty", hi=1.0)
        if self.cost == 0 and self.value == 0:
            raise ValueError("empty step")

    @property
    def voi(self) -> float:  # expected value of resolving uncertainty, per cost
        return self.value * self.uncertainty / self.cost if self.cost else math.inf

def plan_with_budget(steps, budget, min_voi=0.0):
    """Greedy VoI/cost planner. Returns (selected, spent, skipped). Fail-closed."""
    budget = _num(budget, "budget"); min_voi = _num(min_voi, "min_voi")
    if steps is None or isinstance(steps, (str, bytes, dict)):
        raise ValueError("steps")
    try:
        items = list(steps)
    except TypeError:
        raise ValueError("steps") from None
    names = set()
    for s in items:
        if not isinstance(s, PlanStep):
            raise ValueError("steps")
        if s.name in names:
            raise ValueError("duplicate step name")
        names.add(s.name)
    selected = []; skipped = []; spent = 0.0
    for s in sorted(items, key=lambda x: (-x.voi, x.name)):
        if s.voi < min_voi or spent + s.cost > budget:
            skipped.append(s)
        else:
            selected.append(s); spent += s.cost
    return tuple(selected), spent, tuple(skipped)

@dataclass(frozen=True)
class ActiveDoubt:
    claim: str; belief: float; doubt: float; falsifier: str; next_check: str

    def __post_init__(self):
        _text(self.claim, "claim"); _text(self.falsifier, "falsifier")
        _text(self.next_check, "next_check")
        _num(self.belief, "belief", hi=1.0); _num(self.doubt, "doubt", hi=1.0)

    @property
    def needs_check(self) -> bool:
        return self.doubt >= 0.5 or self.belief < 0.5

def epr_active_doubt(claim, supporting, contradicting, falsifier, next_check):
    """EPR: belief from evidence balance; doubt stays explicit, never hidden."""
    _text(claim, "claim"); _text(falsifier, "falsifier"); _text(next_check, "next_check")
    sup = _num(supporting, "supporting"); con = _num(contradicting, "contradicting")
    total = sup + con  # may overflow to inf for huge finite inputs
    if total == 0:
        belief, doubt = 0.5, 1.0
    else:
        scale = max(sup, con)  # overflow-safe balance
        belief = (sup / scale) / ((sup / scale) + (con / scale))
        thin = 0.0 if math.isinf(total) else 1.0 / (1.0 + total)
        balance = 1.0 - abs(belief - 0.5) * 2
        doubt = max(thin, balance * 0.8)
    return ActiveDoubt(claim, round(belief, 6), round(min(doubt, 1.0), 6),
                       falsifier, next_check)
