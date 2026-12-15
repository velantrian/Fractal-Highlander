"""Deterministic evaluation for Fractal retrieval modes.

This evaluator measures routing and context-shape behavior only. It does not
claim answer quality, factual truth, or provider performance. Those require a
separate corpus/provider-backed evaluation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from time import perf_counter
from typing import Iterable

from core.graphrag_policy import RetrievalMode, apply_mode_weights, plan_retrieval
from core.text_utils import fingerprint, is_mixed_script_identifier
from core.types import SearchResult


COLLECTIONS = ("episodes", "entities", "edges", "communities")
MAX_CASES = 1000
# C-speed gates instead of a per-character category scan (1.7 ms on a
# 9.4k-char Russian query). Tab is the one Cc allowed in a query, never in
# a label. The Cf ranges mirror core/text_utils._FORMAT_RE, verified
# exhaustively against unicodedata.category for this Python.
_SUSPECT_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")
_FORMAT_RE = re.compile(
    "[\u00ad\u0600-\u0605\u061c\u06dd\u070f\u0890\u0891\u08e2"
    "\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f"
    "\ufeff\ufff9-\ufffb\U000110bd\U000110cd\U00013430-\U0001343f"
    "\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0001"
    "\U000e0020-\U000e007f]"
)


def _plain_str(value, field, max_raw):
    """Exact plain str from the real stored characters, bounded first.

    A str subclass can lie in strip()/casefold()/__iter__/__len__: a forced
    "global" mode reported itself as "auto" with routing_correct=True, and a
    "communities" label cleaned itself into "episodes". Rebuilding from the
    stored characters bypasses every override.
    """
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    if str.__len__(value) > max_raw:
        raise ValueError(f"{field} is too long")
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


def _has_bad_chars(text, *, allow_tab=False):
    if _FORMAT_RE.search(text):
        return True
    if not _SUSPECT_RE.search(text):
        return False
    if not allow_tab:
        return True
    return bool(_SUSPECT_RE.search(text.replace("\t", "")))


def _clean_label(value, field, cap=200):
    cleaned = _plain_str(value, field, cap + 64).strip()
    if not cleaned or len(cleaned) > cap or _has_bad_chars(cleaned):
        raise ValueError(f"{field} must be a clean non-empty label")
    return cleaned


def _clean_collections(values, field):
    if isinstance(values, (str, bytes)) or not isinstance(values, (tuple, list)):
        raise ValueError(f"{field} must be a tuple/list of collection names")
    # Unbound iterator/len: a tuple/list subclass cannot inject entries the
    # real container does not hold, and the raw size is bounded before scan.
    raw_len = tuple.__len__(values) if isinstance(values, tuple) else list.__len__(values)
    if raw_len > 64:
        raise ValueError(f"{field} has too many entries")
    iterator = tuple.__iter__(values) if isinstance(values, tuple) else list.__iter__(values)
    cleaned = []
    for value in iterator:
        name = _clean_label(value, field, 64).casefold()
        if name not in COLLECTIONS:
            raise ValueError(f"unknown collection in {field}: {name!r}")
        if name not in cleaned:  # duplicates must not inflate coverage/leakage
            cleaned.append(name)
    return tuple(cleaned)


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    query: str
    expected_mode: RetrievalMode
    required_collections: tuple[str, ...]
    forbidden_collections: tuple[str, ...] = ()

    def __post_init__(self):
        case_id = _clean_label(self.case_id, "case_id")
        if is_mixed_script_identifier(case_id):
            # "cаse-1" (Cyrillic а) renders as "case-1": a look-alike id
            # would pass duplicate detection as a second, distinct case.
            raise ValueError("case_id must not mix confusable scripts")
        object.__setattr__(self, "case_id", case_id)
        query = _plain_str(self.query, "query", 10000)
        if not query.strip() or _has_bad_chars(query, allow_tab=True):
            # Newlines/control/line-separators in a query forge extra lines
            # in any log or report that embeds the row verbatim.
            raise ValueError("query must be a non-empty single-line string up to 10000 chars")
        object.__setattr__(self, "query", query)
        if not isinstance(self.expected_mode, RetrievalMode):
            raise ValueError("expected_mode must be a RetrievalMode")
        required = _clean_collections(self.required_collections, "required_collections")
        if not required:
            # No required collection measures nothing; coverage would
            # otherwise report a fake perfect 1.0.
            raise ValueError("required_collections must not be empty")
        forbidden = _clean_collections(self.forbidden_collections, "forbidden_collections")
        if set(required) & set(forbidden):
            raise ValueError("a collection cannot be both required and forbidden")
        object.__setattr__(self, "required_collections", required)
        object.__setattr__(self, "forbidden_collections", forbidden)


CASES: tuple[EvalCase, ...] = (
    EvalCase(
        "local-decision",
        "What did I decide about the Reader pipeline?",
        RetrievalMode.LOCAL,
        ("episodes", "entities", "edges"),
        ("communities",),
    ),
    EvalCase(
        "global-themes",
        "What are the main themes across the whole corpus?",
        RetrievalMode.GLOBAL,
        ("communities",),
        ("episodes", "entities", "edges"),
    ),
    EvalCase(
        "drift-relationship",
        "Why are Crystal and Titan connected and what broader pattern explains it?",
        RetrievalMode.DRIFT,
        ("episodes", "entities", "edges", "communities"),
    ),
    EvalCase(
        "local-specific",
        "When was the Graphiti cleanup merged?",
        RetrievalMode.LOCAL,
        ("episodes", "entities", "edges"),
        ("communities",),
    ),
    EvalCase(
        "global-trends-ru",
        "Какие общие тенденции видны во всех проектах?",
        RetrievalMode.GLOBAL,
        ("communities",),
        ("episodes", "entities", "edges"),
    ),
    EvalCase(
        "drift-causal-ru",
        "Почему эти решения связаны и как они влияют друг на друга?",
        RetrievalMode.DRIFT,
        ("episodes", "entities", "edges", "communities"),
    ),
)


def _fixture() -> SearchResult:
    return SearchResult(
        episodes=[{"uuid": "ep1", "score": 0.90}, {"uuid": "ep2", "score": 0.70}],
        entities=[{"uuid": "en1", "score": 0.85}, {"uuid": "en2", "score": 0.65}],
        edges=[{"uuid": "ed1", "score": 0.80}, {"uuid": "ed2", "score": 0.60}],
        communities=[{"uuid": "co1", "score": 0.95}, {"uuid": "co2", "score": 0.75}],
        total_episodes=2,
        total_entities=2,
        total_edges=2,
        total_communities=2,
    )


def _nonempty_collections(result: SearchResult) -> set[str]:
    return {
        name
        for name in ("episodes", "entities", "edges", "communities")
        if getattr(result, name)
    }


def _revalidated(case) -> EvalCase:
    """Rebuild an exact EvalCase from the instance's stored fields.

    Construction-time validation alone is not evidence: a subclass can
    override __post_init__ to skip it (empty required_collections then
    reported coverage 1.0), and object.__setattr__ can mutate a frozen
    case after creation. What is evaluated must be what was validated.
    """
    if not isinstance(case, EvalCase):
        raise ValueError("case must be an EvalCase")
    fields = object.__getattribute__(case, "__dict__")
    if not isinstance(fields, dict):
        raise ValueError("case must be an EvalCase")
    try:
        return EvalCase(
            dict.__getitem__(fields, "case_id"),
            dict.__getitem__(fields, "query"),
            dict.__getitem__(fields, "expected_mode"),
            dict.__getitem__(fields, "required_collections"),
            dict.__getitem__(fields, "forbidden_collections"),
        )
    except KeyError:
        raise ValueError("case is missing required fields") from None


def evaluate_case(case: EvalCase, requested_mode: str = "auto") -> dict:
    case = _revalidated(case)
    requested_mode = _plain_str(requested_mode, "requested_mode", 64).strip().casefold()
    if not requested_mode or len(requested_mode) > 32 or _has_bad_chars(requested_mode):
        raise ValueError("requested_mode must be a clean short label")
    started = perf_counter()
    plan = plan_retrieval(case.query, requested_mode)
    # _fixture() already builds fresh lists/dicts per call; deepcopying it
    # only inflated the measured policy latency.
    result = apply_mode_weights(_fixture(), plan)
    elapsed_ms = (perf_counter() - started) * 1000
    present = _nonempty_collections(result)

    # A forced mode proves nothing about routing: report None, not True.
    routing_correct = (
        plan.effective_mode is case.expected_mode if requested_mode == "auto" else None
    )
    required_coverage = (
        sum(1 for name in case.required_collections if name in present) / len(case.required_collections)
        if case.required_collections else 1.0
    )
    forbidden_leakage = (
        sum(1 for name in case.forbidden_collections if name in present) / len(case.forbidden_collections)
        if case.forbidden_collections else 0.0
    )
    shape_score = max(0.0, required_coverage - forbidden_leakage)

    return {
        "case_id": case.case_id,
        "query": case.query,
        "requested_mode": requested_mode,
        "effective_mode": plan.effective_mode.value,
        "expected_mode": case.expected_mode.value,
        "routing_correct": routing_correct,
        "routing_evaluated": requested_mode == "auto",
        "required_coverage": round(required_coverage, 4),
        "forbidden_leakage": round(forbidden_leakage, 4),
        "shape_score": round(shape_score, 4),
        "present_collections": sorted(present),
        "policy_latency_ms": round(elapsed_ms, 4),
        "authoritative": plan.authoritative,
        "writes_performed": plan.writes_performed,
    }


def evaluate_suite(cases: Iterable[EvalCase] = CASES) -> dict:
    if isinstance(cases, (str, bytes, dict)) or cases is None:
        raise ValueError("cases must be an iterable of EvalCase")
    try:
        iterator = iter(cases)
    except TypeError:
        raise ValueError("cases must be an iterable of EvalCase") from None
    case_list = []
    try:
        for case in iterator:
            case_list.append(case)
            if len(case_list) > MAX_CASES:
                # Stop at MAX+1: list(cases) first would consume an endless
                # iterable whole before the cap ever fired.
                raise ValueError(f"at most {MAX_CASES} cases per suite")
    except ValueError:
        raise
    except Exception:
        # A failing source iterable must not leak its raw error (paths,
        # URIs) into the evaluation report path.
        raise ValueError("cases iterable failed while reading") from None
    validated = [_revalidated(case) for case in case_list]
    ids = [case.case_id.casefold() for case in validated]
    if len(set(ids)) != len(ids):
        # Repeating one case is not more evidence; it would inflate accuracy.
        # Case variants ("CASE-1" vs "case-1") are the same identifier.
        raise ValueError("duplicate case_id in suite")
    signatures = [
        (
            fingerprint(case.query),
            case.expected_mode,
            tuple(sorted(case.required_collections)),
            tuple(sorted(case.forbidden_collections)),
        )
        for case in validated
    ]
    if len(set(signatures)) != len(signatures):
        # The same measurement under a fresh id (even re-cased/re-spaced)
        # is one piece of evidence, not several: repeats inflate accuracy.
        raise ValueError("duplicate case measurement in suite")
    case_list = validated
    rows = [evaluate_case(case, "auto") for case in case_list]
    count = len(rows)
    # An empty suite measured nothing: None, not a fake 0% (or 100%).
    routing_accuracy = sum(1 for row in rows if row["routing_correct"]) / count if count else None
    mean_shape = sum(row["shape_score"] for row in rows) / count if count else None
    mean_latency = sum(row["policy_latency_ms"] for row in rows) / count if count else None
    return {
        "suite": "retrieval-mode-policy-v1",
        "case_count": count,
        "routing_accuracy": round(routing_accuracy, 4) if routing_accuracy is not None else None,
        "mean_shape_score": round(mean_shape, 4) if mean_shape is not None else None,
        "mean_policy_latency_ms": round(mean_latency, 4) if mean_latency is not None else None,
        "rows": rows,
        "claims": {
            "measures_answer_quality": False,
            "measures_truth": False,
            "measures_live_db_latency": False,
            "measures_policy_routing": True,
            "measures_context_shape": True,
        },
    }
