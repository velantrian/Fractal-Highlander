"""Experimental Observer line for Fractal Highlander.

Velan's idea (2026-12-15): an LLM lacks an observing module that holds the
overall essence and knows where to look, instead of looking at everything at
once.  This module is that observer *outside* the weights: an EssenceState
(gist, goal, index/map, open questions, contradictions, provenance) plus a
planner that selects a small evidence subgraph/context under a budget.

Experimental and opt-in: nothing here changes existing retrieval, context
building or verification.  The observer selects where to look; it is not a
truth authority and never confirms claims by itself.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

EXPERIMENTAL = True
_MAX_TEXT = 4_000
_MAX_ITEMS = 512
_MAX_KEYWORDS = 64
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
# C-speed invisible gate (per-char category scan cost ~18 ms per 100k
# evidence chars): Cc except \n\t, Cf, Cs, Zl, Zp, variation selectors
# and enclosing marks (invisible identity twins).
_INVISIBLE_RE = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff"
    "\u00ad\u0600-\u0605\u061c\u06dd\u070f\u0890\u0891\u08e2"
    "\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f"
    "\ufeff\ufff9-\ufffb\U000110bd\U000110cd\U00013430-\U0001343f"
    "\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0001"
    "\U000e0020-\U000e007f\ufe00-\ufe0f\U000e0100-\U000e01ef"
    "\u0488\u0489\u20d0-\u20f0\ua670-\ua672\ua674-\ua67d]")
_GRAPH_WORDS = {"graph", "path", "route", "node", "edge", "граф", "путь",
                "маршрут", "узел", "ребро", "связь", "связи"}
_MEMORY_WORDS = {"remember", "memory", "episode", "память", "эпизод",
                 "вспомни", "раньше"}
_DOC_WORDS = {"document", "doc", "source", "документ", "источник", "файл"}


def _plain(value, max_chars=_MAX_TEXT):
    if not isinstance(value, str) or str.__len__(value) > max_chars:
        raise ValueError("expected bounded plain text")
    text = value if type(value) is str else str.encode(
        value, "utf-8", "surrogatepass").decode("utf-8", "surrogatepass")
    if _INVISIBLE_RE.search(text):
        raise ValueError("invisible characters are not allowed")
    cleaned = unicodedata.normalize("NFKC", text).strip()
    if len(cleaned) > max_chars:  # NFKC expansion must not bypass the cap
        raise ValueError("expected bounded plain text")
    return cleaned


def _plain_id(value, max_chars=256):
    """Single-line identity: no whitespace/control, no mixed look-alike
    scripts — a newline id forged evidence lines, a homoglyph id minted
    a twin place to look."""
    from core.text_utils import is_mixed_script_identifier
    text = _plain(value, max_chars)
    if not text or any(ch.isspace() for ch in text):
        raise ValueError("identifier must be one non-empty token")
    if is_mixed_script_identifier(text):
        raise ValueError("identifier mixes look-alike scripts")
    return text


def _plain_tuple(values, max_items=_MAX_ITEMS):
    if isinstance(values, (str, bytes, dict)):
        raise ValueError("expected a sequence, not text/mapping")
    if isinstance(values, list):
        iterator = list.__iter__(values)
    elif isinstance(values, tuple):
        iterator = tuple.__iter__(values)
    else:
        raise ValueError("expected list/tuple")
    items = []
    for value in iterator:
        items.append(value)
        if len(items) > max_items:
            raise ValueError("too many items")
    return tuple(items)


def _text_tuple(values, max_items=128):
    seen, out = set(), []
    for value in _plain_tuple(values, max_items):
        text = _plain(value, 1_000)
        key = text.casefold()
        if text and key not in seen:  # repeats are not extra evidence
            seen.add(key)
            out.append(text)
    return tuple(out)


def _tokens(text):
    # Unicode letters (German ß/ä, Greek, CJK), not only Latin/Cyrillic;
    # CJK words are meaningful at two characters.
    return {t.casefold() for t in _TOKEN_RE.findall(text)
            if len(t) >= 3 or (len(t) == 2 and ord(t[0]) >= 0x3400)}


@dataclass(frozen=True)
class IndexEntry:
    """One place the observer may look: subgraph, memory, document, tool."""
    entry_id: str
    kind: str  # subgraph | memory | document | operator | claim
    label: str
    keywords: tuple = ()
    source_ref: str = ""

    def __post_init__(self):
        object.__setattr__(self, "entry_id", _plain_id(self.entry_id))
        kind = _plain(self.kind, 64).casefold()
        if kind not in {"subgraph", "memory", "document", "operator", "claim"}:
            raise ValueError("unknown index kind")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "label", _plain(self.label, 1_000))
        object.__setattr__(self, "keywords",
                           _text_tuple(self.keywords, _MAX_KEYWORDS))
        object.__setattr__(self, "source_ref", _plain(self.source_ref, 1_000))
        if not self.entry_id or not self.label:
            raise ValueError("entry_id and label are required")


@dataclass(frozen=True)
class Contradiction:
    topic: str
    positions: tuple
    decided_by: str = ""

    def __post_init__(self):
        object.__setattr__(self, "topic", _plain(self.topic, 1_000))
        object.__setattr__(self, "positions", _text_tuple(self.positions, 16))
        object.__setattr__(self, "decided_by", _plain(self.decided_by, 256))
        if len(self.positions) < 2:  # after casefold dedupe in _text_tuple
            raise ValueError("a contradiction needs at least two positions")


@dataclass(frozen=True)
class EssenceState:
    """The held essence: gist + goal + map/index, not the whole corpus."""
    owner: str
    scope: str
    gist: str
    goal: str
    index: tuple = ()
    open_questions: tuple = ()
    contradictions: tuple = ()
    provenance: tuple = ()
    version: int = 1
    updated_at: str = ""

    def __post_init__(self):
        object.__setattr__(self, "owner", _plain_id(self.owner))
        object.__setattr__(self, "scope", _plain_id(self.scope))
        object.__setattr__(self, "gist", _plain(self.gist))
        object.__setattr__(self, "goal", _plain(self.goal))
        index = _plain_tuple(self.index)
        if any(type(e) is not IndexEntry for e in index):
            raise ValueError("index entries must be exact IndexEntry")
        ids = [e.entry_id.casefold() for e in index]
        if len(set(ids)) != len(ids):  # case twins are one identity
            raise ValueError("duplicate index entry_id")
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "open_questions",
                           _text_tuple(self.open_questions))
        contradictions = _plain_tuple(self.contradictions, 128)
        if any(type(c) is not Contradiction for c in contradictions):
            raise ValueError("contradictions must be exact Contradiction")
        object.__setattr__(self, "contradictions", contradictions)
        object.__setattr__(self, "provenance", _text_tuple(self.provenance))
        if type(self.version) is not int or not 1 <= self.version <= 10**9:
            raise ValueError("version must be a bounded plain int")
        object.__setattr__(self, "updated_at", _plain(self.updated_at, 128))
        if not self.owner or not self.scope or not self.gist:
            raise ValueError("owner, scope and gist are required")

    def revise(self, *, gist=None, goal=None, add_questions=(),
               add_contradictions=(), add_provenance=(), updated_at=""):
        """New version; old essence is superseded, never silently mutated."""
        return EssenceState(
            owner=self.owner, scope=self.scope,
            gist=self.gist if gist is None else gist,
            goal=self.goal if goal is None else goal,
            index=self.index,
            open_questions=self.open_questions + _plain_tuple(add_questions),
            contradictions=self.contradictions + _plain_tuple(add_contradictions, 128),
            provenance=self.provenance + _plain_tuple(add_provenance),
            version=self.version + 1, updated_at=updated_at)


def _id_tuple(values, max_items=_MAX_ITEMS):
    ids = tuple(_plain_id(v) for v in _plain_tuple(values, max_items))
    if len({i.casefold() for i in ids}) != len(ids):
        raise ValueError("duplicate ids")
    return ids


@dataclass(frozen=True)
class ObserverPlan:
    question: str
    selected_ids: tuple
    excluded_ids: tuple
    routes: tuple
    budget_chars: int
    status: str  # planned | unknown
    reason: str = ""

    def __post_init__(self):
        # A directly forged plan previously rendered foreign lines twice
        # under a 10**9 budget with status ok.
        object.__setattr__(self, "question", _plain(self.question))
        object.__setattr__(self, "selected_ids", _id_tuple(self.selected_ids))
        object.__setattr__(self, "excluded_ids", _id_tuple(self.excluded_ids))
        if {i.casefold() for i in self.selected_ids} & {
                i.casefold() for i in self.excluded_ids}:
            raise ValueError("selected and excluded overlap")
        object.__setattr__(self, "routes", _text_tuple(self.routes, 32))
        if type(self.budget_chars) is not int or not 0 <= self.budget_chars <= 10**7:
            raise ValueError("budget_chars must be bounded plain int")
        status = _plain(self.status, 64).casefold()
        if status not in {"planned", "unknown"}:
            raise ValueError("unknown plan status")
        if status == "planned" and not self.selected_ids:
            raise ValueError("planned needs a place to look")
        if status == "unknown" and self.selected_ids:
            raise ValueError("unknown plan selects nothing")
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "reason", _plain(self.reason, 1_000))


@dataclass(frozen=True)
class ObserverContext:
    text: str
    selected_ids: tuple
    omitted_ids: tuple
    chars: int
    status: str  # ok | unknown | truncated

    def __post_init__(self):
        object.__setattr__(self, "text", _plain(self.text, 10**7))
        object.__setattr__(self, "selected_ids", _id_tuple(self.selected_ids))
        object.__setattr__(self, "omitted_ids", _id_tuple(self.omitted_ids))
        if type(self.chars) is not int or self.chars != len(self.text):
            raise ValueError("chars must match text")
        status = _plain(self.status, 64).casefold()
        if status not in {"ok", "unknown", "truncated"}:
            raise ValueError("unknown context status")
        if status == "ok" and (not self.selected_ids or self.omitted_ids):
            raise ValueError("ok needs selected and nothing omitted")
        object.__setattr__(self, "status", status)


class ObserverPlanner:
    """Choose where to look from essence + question, under a budget."""

    def __init__(self, *, max_selected=12):
        if type(max_selected) is not int or not 1 <= max_selected <= 128:
            raise ValueError("max_selected must be bounded plain int")
        self.max_selected = max_selected

    def plan(self, question, state, *, budget_chars=8_000):
        if type(state) is not EssenceState:
            raise ValueError("state must be exact EssenceState")
        # Rebuild from stored fields: a frozen state mutated via
        # object.__setattr__ must not plan from forged essence/index.
        state = EssenceState(
            owner=state.owner, scope=state.scope, gist=state.gist,
            goal=state.goal,
            index=tuple(IndexEntry(e.entry_id, e.kind, e.label,
                                   e.keywords, e.source_ref)
                        for e in _plain_tuple(state.index)),
            open_questions=state.open_questions,
            contradictions=tuple(Contradiction(c.topic, c.positions,
                                               c.decided_by)
                                 for c in _plain_tuple(state.contradictions, 128)),
            provenance=state.provenance, version=state.version,
            updated_at=state.updated_at)
        question = _plain(question)
        if type(budget_chars) is not int or not 0 <= budget_chars <= 10**7:
            raise ValueError("budget_chars must be bounded plain int")
        q_tokens = _tokens(question)
        essence_tokens = _tokens(state.gist + " " + state.goal)
        scored = []
        for entry in state.index:
            entry_tokens = _tokens(entry.label) | {
                t for kw in entry.keywords for t in _tokens(kw)}
            question_hits = len(q_tokens & entry_tokens)
            score = 3 * question_hits + len(essence_tokens & entry_tokens)
            # Essence ranks places to look; it must not invent relevance
            # for a question that matches nothing in the index.
            if question_hits:
                scored.append((score, entry.entry_id, entry.kind,
                               entry.label.casefold(),
                               frozenset(k.casefold() for k in entry.keywords)))
        scored.sort(key=lambda item: (-item[0], item[1]))
        # Identical label+keywords under fresh ids is one place repeated,
        # not twelve places: keep the best, let diverse entries in.
        seen_shapes, deduped = set(), []
        for item in scored:
            shape = (item[3], item[4])
            if shape not in seen_shapes:
                seen_shapes.add(shape)
                deduped.append(item)
        scored = deduped
        selected = tuple(item[1] for item in scored[:self.max_selected])
        excluded = tuple(e.entry_id for e in state.index
                         if e.entry_id not in selected)
        routes = []
        if q_tokens & _GRAPH_WORDS:
            routes.append("graph_operator")
        if q_tokens & _MEMORY_WORDS:
            routes.append("memory")
        if q_tokens & _DOC_WORDS:
            routes.append("document")
        routes.extend(sorted({item[2] for item in scored[:self.max_selected]}))
        routes.append("verifier")
        routes = list(dict.fromkeys(routes))
        if not selected:
            return ObserverPlan(question, (), excluded, tuple(routes),
                                budget_chars, "unknown",
                                "essence index has no matching place to look")
        return ObserverPlan(question, selected, excluded, tuple(routes),
                            budget_chars, "planned")

    def apply(self, plan, lines):
        """Render only planned evidence lines within budget.

        ``lines`` maps entry_id -> evidence text.  Missing planned lines make
        the context unknown rather than silently complete.
        """
        if type(plan) is not ObserverPlan:
            raise ValueError("plan must be exact ObserverPlan")
        plan = ObserverPlan(plan.question, plan.selected_ids,
                            plan.excluded_ids, plan.routes,
                            plan.budget_chars, plan.status, plan.reason)
        if type(lines) is not dict:
            raise ValueError("lines must be exact dict")
        rendered, selected, omitted = [], [], []
        used = 0
        missing = False
        for entry_id in plan.selected_ids:
            raw = dict.get(lines, entry_id)
            if raw is None:
                missing = True
                omitted.append(entry_id)
                continue
            text = _plain(raw, 100_000)
            # Continuation lines are indented: evidence text must not
            # forge another entry's "[id] ..." line in the context.
            block = f"[{entry_id}] " + text.replace("\n", "\n  ")
            if used + len(block) > plan.budget_chars:
                omitted.append(entry_id)
                continue
            rendered.append(block)
            selected.append(entry_id)
            used += len(block) + 1
        status = "unknown" if missing or not selected else (
            "truncated" if omitted else "ok")
        text = "\n".join(rendered)
        return ObserverContext(text, tuple(selected), tuple(omitted),
                               len(text), status)
