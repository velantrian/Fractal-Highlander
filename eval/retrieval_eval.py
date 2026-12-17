"""Deterministic evaluation for Fractal retrieval modes.

This evaluator measures routing and context-shape behavior only. It does not
claim answer quality, factual truth, or provider performance. Those require a
separate corpus/provider-backed evaluation.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from time import perf_counter
from typing import Iterable

from core.access_gate import _identity_key
from core.graphrag_policy import RetrievalMode, apply_mode_weights, plan_retrieval
from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MC_VIRAMA_GLYPHS,
    fingerprint,
    has_identifier_dot_lookalike,
    is_mixed_script_identifier,
)
from core.types import SearchResult


COLLECTIONS = ("episodes", "entities", "edges", "communities")
MAX_CASES = 1000
# C-speed gates instead of a per-character category scan (1.7 ms on a
# 9.4k-char Russian query). Tab is the one Cc allowed in a query, never in
# a label. The Cf ranges mirror core/text_utils._FORMAT_RE, verified
# exhaustively against unicodedata.category for this Python.
_SUSPECT_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")
# Invisible/blank glyphs the format/control gates miss: private-use (Co),
# braille/Hangul blanks, object replacement, variation selectors, CGJ
# U+034F and the 16 Mc viramas (central registry core.text_utils.MC_VIRAMA_GLYPHS) / musical stems (render as nothing after a
# base letter; a visible Mc vowel sign such as U+093E stays legal). They
# mint twin case_ids/queries ("case-1" vs "case-1\u2800",
# "what\u034f themes") that duplicate detection and reports read as
# distinct cases, inflating suite evidence.
_INVISIBLE_RE = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\ufe00-\ufe0f\uffa0\ufffc\U00013441\U00013442\U0001d159"
    + "".join(re.escape(c) for c in sorted(MC_VIRAMA_GLYPHS))
    + "\ue000-\uf8ff\U000e0100-\U000e01ef\U000f0000-\U000ffffd"
    "\U00100000-\U0010fffd]"
)
_NONSPACE_ZS_RE = re.compile("[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
# Separator twins (dash/dot/apostrophe/slash/colon/backslash/pipe
# look-alikes, central registries) render as the honest ASCII
# separator while comparing different: "case\u20101" beside "case-1"
# passed duplicate detection as a second, distinct case. Honest
# ASCII -._/:\\| stay legal.
_SEPARATOR_TWINS = (
    IDENTIFIER_SEPARATOR_LOOKALIKES
    | IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
    | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
)
_VISIBLE_BASE_RE = re.compile(r"[^\W_]", re.UNICODE)
_FORMAT_RE = re.compile(
    "[\u00ad\u0600-\u0605\u061c\u06dd\u070f\u0890\u0891\u08e2"
    "\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f"
    "\ufeff\ufff9-\ufffb\U000110bd\U000110cd\U00013430-\U0001343f"
    "\u180b-\u180d\u180f\U00013440\U00013447-\U00013455\U00016fe4"
    "\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0001"
    "\U000e0020-\U000e007f]"
)

def _isinstance_safe(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # RuntimeError/KeyboardInterrupt/SystemExit escaped verbatim with
    # its secret at every classification site (2026-12-17 probe:
    # HOLES=35/38 across case fields, collections, evaluate_case and
    # evaluate_suite). Sync pure classification, no await point: a
    # forged BaseException is just "not that type", an honest refusal.
    # Same mirror as core/dedupe_review._isinstance_safe.
    try:
        return isinstance(value, types)
    except BaseException:
        return False


def _plain_str(value, field, max_raw):
    """Exact plain str from the real stored characters, bounded first.

    A str subclass can lie in strip()/casefold()/__iter__/__len__: a forced
    "global" mode reported itself as "auto" with routing_correct=True, and a
    "communities" label cleaned itself into "episodes". Rebuilding from the
    stored characters bypasses every override.
    """
    if not _isinstance_safe(value, str):
        raise ValueError(f"{field} must be a string")
    try:
        if str.__len__(value) > max_raw:
            raise ValueError(f"{field} is too long")
        if type(value) is str:
            return value
        return str.__getitem__(value, slice(None))
    except TypeError:
        # Stateful __class__ (str on classification, int after): the
        # base read refuses; that is a clean refusal, not a raw leak.
        raise ValueError(f"{field} must be a string") from None


def _has_bad_chars(text, *, allow_tab=False):
    if _FORMAT_RE.search(text) or _INVISIBLE_RE.search(text):
        return True
    if not _SUSPECT_RE.search(text):
        return False
    if not allow_tab:
        return True
    return bool(_SUSPECT_RE.search(text.replace("\t", "")))


def _clean_label(value, field, cap=200):
    # NFC first: an NFD spelling is the same label, not a twin case.
    cleaned = unicodedata.normalize("NFC", _plain_str(value, field, cap + 64)).strip()
    if (
        not cleaned
        or len(cleaned) > cap
        # NFKC-compatibility twins (fullwidth/math-bold/circled/
        # ligature/superscript/micro) render as the plain case_id yet
        # pass duplicate detection as a second, distinct case.
        or unicodedata.normalize("NFKC", cleaned) != cleaned
        or _has_bad_chars(cleaned)
        or _NONSPACE_ZS_RE.search(cleaned)
        or not _VISIBLE_BASE_RE.search(cleaned)
        # Cn (unassigned) / Co / enclosing marks render as nothing or an
        # overlay; labels are short, so a category scan is cheap here.
        or any(unicodedata.category(ch) in ("Cn", "Co", "Me") for ch in cleaned)
        or any(ch in _SEPARATOR_TWINS for ch in cleaned)
        or has_identifier_dot_lookalike(cleaned)
    ):
        raise ValueError(f"{field} must be a clean non-empty label")
    return cleaned


def _clean_collections(values, field):
    # Classify once: a stateful __class__ must not flip tuple->list
    # between the gate and the unbound base reads below.
    is_tuple = _isinstance_safe(values, tuple)
    if not is_tuple and not _isinstance_safe(values, list):
        raise ValueError(f"{field} must be a tuple/list of collection names")
    # Unbound iterator/len: a tuple/list subclass cannot inject entries the
    # real container does not hold, and the raw size is bounded before scan.
    try:
        raw_len = tuple.__len__(values) if is_tuple else list.__len__(values)
        if raw_len > 64:
            raise ValueError(f"{field} has too many entries")
        iterator = tuple.__iter__(values) if is_tuple else list.__iter__(values)
        items = list(iterator)
    except TypeError:
        raise ValueError(f"{field} must be a tuple/list of collection names") from None
    cleaned = []
    for value in items:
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
        # NFC + plain-space folding: NBSP/NFD spellings are the same query
        # in reports as fingerprint() already treats them in signatures.
        query = _NONSPACE_ZS_RE.sub(
            " ", unicodedata.normalize("NFC", _plain_str(self.query, "query", 10000))
        )
        if (
            not query.strip()
            or _has_bad_chars(query, allow_tab=True)
            # Cn (unassigned) glyphs render as nothing: the same query
            # +/- U+0378/U+2065/U+FFF0 was attested as two distinct
            # measurements. Distinct-char scan, so a long query costs
            # its alphabet, not its length (as in _clean_label's Cn gate).
            or any(unicodedata.category(ch) == "Cn" for ch in set(query))
            # Invisible/combining-only query measures nothing yet would be
            # attested with a routing verdict.
            or not _VISIBLE_BASE_RE.search(query)
        ):
            # Newlines/control/line-separators in a query forge extra lines
            # in any log or report that embeds the row verbatim.
            raise ValueError("query must be a non-empty single-line string up to 10000 chars")
        object.__setattr__(self, "query", query)
        if not _isinstance_safe(self.expected_mode, RetrievalMode):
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
    if not _isinstance_safe(case, EvalCase):
        raise ValueError("case must be an EvalCase")
    # Read the real instance dict through EvalCase's own getset
    # descriptor: object.__getattribute__(case, "__dict__") invokes a
    # subclass @property __dict__, which attested an invented case
    # from an object.__new__ shell (case_id="forged", shape 1.0) and
    # leaked its raw RuntimeError when the property raised.
    try:
        fields = EvalCase.__dict__["__dict__"].__get__(case, EvalCase)
    except BaseException:
        raise ValueError("case must be an EvalCase") from None
    if type(fields) is not dict:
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
    except ValueError:
        raise
    except BaseException:
        # A stored field whose hooks raise must not leak its raw error
        # into the evaluation report path.
        raise ValueError("case fields could not be revalidated") from None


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
    if _isinstance_safe(cases, (str, bytes, dict)) or cases is None:
        raise ValueError("cases must be an iterable of EvalCase")
    try:
        iterator = iter(cases)
    except BaseException:
        # Hostile __iter__ raising RuntimeError/KeyboardInterrupt must
        # not leak verbatim either; sync read, forged = refusal.
        raise ValueError("cases must be an iterable of EvalCase") from None
    case_list = []
    try:
        for case in iterator:
            case_list.append(case)
            if len(case_list) > MAX_CASES:
                break
    except BaseException:
        # A failing source iterable must not leak its raw error (paths,
        # URIs) into the evaluation report path.
        raise ValueError("cases iterable failed while reading") from None
    if len(case_list) > MAX_CASES:
        # Stop at MAX+1: list(cases) first would consume an endless
        # iterable whole before the cap ever fired. Raised outside the
        # read guard so a hostile iterator's own ValueError (secret in
        # its message) is sanitised above, never re-raised as the cap.
        raise ValueError(f"at most {MAX_CASES} cases per suite")
    validated = [_revalidated(case) for case in case_list]
    ids = [_identity_key(case.case_id) for case in validated]
    if len(set(ids)) != len(ids):
        # Repeating one case is not more evidence; it would inflate accuracy.
        # Case variants ("CASE-1" vs "case-1") are the same identifier, and
        # so are visual twins ("case-1"/"case-l", "case-0"/"case-o",
        # Latin "ace" beside Cyrillic "асе"): the mixed-script check on a
        # single id cannot see a pure-script homoglyph beside its twin
        # (probed 2026-12-17). Central identity key, no local copy.
        raise ValueError("duplicate case_id in suite")
    def query_fingerprint(case):
        # Mn/Me fold: "connected\u0301" / "connected\u20dd" route
        # identically to "connected" (the policy drops Me outright),
        # so fingerprinting the raw query let one measurement pose as
        # two cases. Composable accents already NFC-folded into base
        # letters at construction ("Why\u0301" -> "Whý"), so NFD first
        # to expose them again before folding. ASCII queries cannot
        # carry Mn/Me, skip the scan.
        return fingerprint(
            case.query
            if case.query.isascii()
            else "".join(
                ch
                for ch in unicodedata.normalize("NFD", case.query)
                if unicodedata.category(ch) not in ("Mn", "Me")
            )
        )

    query_fingerprints = [query_fingerprint(case) for case in validated]
    modes_by_query = {}
    for fp, case in zip(query_fingerprints, validated):
        previous = modes_by_query.setdefault(fp, case.expected_mode)
        if previous is not case.expected_mode:
            # The same query expecting LOCAL in one case and GLOBAL in
            # another is a contradiction in the suite, not two cases:
            # counting both inflates the denominator and guarantees one
            # fake "failure" (or lets a suite pad its size with
            # self-contradicting rows). Refuse so the conflict is fixed,
            # not averaged over. (Same query + same mode measuring a
            # different collection shape stays a distinct measurement;
            # an exact repeat is refused by the signature check below.)
            raise ValueError(
                "duplicate query in suite with conflicting expected_mode"
            )
    signatures = [
        (
            query_fingerprints[index],
            case.expected_mode,
            tuple(sorted(case.required_collections)),
            tuple(sorted(case.forbidden_collections)),
        )
        for index, case in enumerate(validated)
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
            # An empty suite measured nothing: claiming routing/shape
            # measurement at case_count=0 attested evidence never read.
            "measures_policy_routing": count > 0,
            "measures_context_shape": count > 0,
        },
    }
