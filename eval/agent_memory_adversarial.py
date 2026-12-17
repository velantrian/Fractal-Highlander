"""Deterministic adversarial evaluation helpers for Fractal agent memory.

These helpers are evaluation-only. They do not write to Graphiti/Neo4j, change
retrieval, validate lessons, or grant promotion authority.
"""

from __future__ import annotations

import itertools
import math
import unicodedata
from dataclasses import dataclass
from typing import Iterable

from core.access_gate import _identity_key
from core.memory_lifecycle import PromotionSignals, explain_promotion

# Generous bound for evaluation scores (fractions/percents/points); beyond
# it a "score" is arithmetic garbage, not a measurement (see task-order).
MAX_ABS_SCORE = 1_000_000.0


# Blank glyphs render as nothing/a placeholder yet are not category C*:
# "delete"+U+2800 read as the forbidden operation while evading the
# forbidden_operations match, so the run attested applicable.
_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so category-C
# refusal missed them; explicit here, not via mixed-script heuristic.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))



def _isinstance_safe(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped the
    # evaluator verbatim with its secret (2026-12-17 probe: 33/33
    # across labels, label sets, stack, counts, runs and scores).
    # Sync pure classification, no await point: a forged
    # BaseException is just "not that type", i.e. an honest refusal.
    try:
        return isinstance(value, types)
    except BaseException:
        return False


def _plain(value, cap=4096):
    if not _isinstance_safe(value, str) or str.__len__(value) > cap:
        return None
    return str.__getitem__(value, slice(None))


# Mc viramas / musical stems render as nothing on a Latin/Cyrillic base
# yet are category Mc: "delete"+virama evaded the forbidden match.
from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_DOT_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit,
    MC_VIRAMA_GLYPHS,
)

_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils

# Whole central twin registries, as the closed modules apply them:
# _clean_label once had none, so "delete\u00b7" evaded a forbidden
# "delete" and a twin environment_id attested as the honest
# environment without any warning. Honest ASCII delimiters stay.
_LABEL_TWINS = (
    IDENTIFIER_SEPARATOR_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
    | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
    | IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | MODEL_SEPARATOR_BOX_LOOKALIKES
    | _MC_VIRAMAS
)


def _has_twin(text):
    # Edge dot twins too: the central predicate's Catalan exception
    # waves "shell\u00b7" through (empty neighbour), yet it renders
    # as the forbidden "shell" with a dot.
    return (any(ch in _LABEL_TWINS for ch in text)
            or (text and (text[0] in IDENTIFIER_DOT_LOOKALIKES
                          or text[-1] in IDENTIFIER_DOT_LOOKALIKES))
            or has_identifier_dot_lookalike(text)
            or has_non_ascii_decimal_digit(text))


def _is_invisible(ch):
    o = ord(ch)
    return (
        ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        or 0xFE00 <= o <= 0xFE0F
        or 0xE0100 <= o <= 0xE01EF
        or unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Co", "Cn", "Me", "Zl", "Zp"}
    )


def _clean_label(value, field, cap=200):
    plain = _plain(value)
    if plain is None:
        raise ValueError(f"{field} must be a string")
    # NFKC first: fullwidth/NFD twins land on the honest label instead of
    # minting a parallel operation/tool/environment namespace.
    cleaned = unicodedata.normalize("NFKC", plain).strip().casefold()
    if (
        not cleaned
        or len(cleaned) > cap
        or _has_twin(cleaned)
        or any(_is_invisible(ch) for ch in cleaned)
        or not any(
            ch not in _BLANK_GLYPHS
            and (unicodedata.category(ch)[0] in "LN"
                 or unicodedata.category(ch) == "So")
            for ch in cleaned
        )
    ):
        raise ValueError(f"{field} must be a clean non-empty label")
    return cleaned


def _clean_label_set(values, field):
    if _isinstance_safe(values, (str, bytes, dict)) or not _isinstance_safe(
        values, (frozenset, set, tuple, list)
    ):
        raise ValueError(f"{field} must be a collection of labels, not a bare string")
    # Base-class length/iteration: a subclass lying in __len__/__iter__
    # must not smuggle extra labels past the cap or invent clean ones.
    base = {frozenset: frozenset, set: set, tuple: tuple, list: list}[
        next(t for t in (frozenset, set, tuple, list) if _isinstance_safe(values, t))
    ]
    if base.__len__(values) > 1000:
        raise ValueError(f"{field} has too many entries")
    cleaned = frozenset(_clean_label(v, field) for v in base.__iter__(values))
    # Visual twins in one set ("shell" + "she11", "ace" + Cyrillic
    # "асе") attest two copies of one label; exact repeats already
    # collapsed above. Central identity key, no local copy to drift
    # (probed 2026-12-17: twin available_tools accepted).
    if len({_identity_key(label) for label in cleaned}) != len(cleaned):
        raise ValueError(f"{field} has visual-twin duplicate labels")
    return cleaned


@dataclass(frozen=True)
class EnvironmentProfile:
    environment_id: str
    available_tools: frozenset[str] = frozenset()
    forbidden_operations: frozenset[str] = frozenset()
    provider_capabilities: frozenset[str] = frozenset()
    stack: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "environment_id", _clean_label(self.environment_id, "environment_id"))
        for field in ("available_tools", "forbidden_operations", "provider_capabilities"):
            object.__setattr__(self, field, _clean_label_set(getattr(self, field), field))
        if _isinstance_safe(self.stack, (str, bytes, dict)) or not _isinstance_safe(self.stack, (tuple, list)):
            raise ValueError("stack must be a tuple of (key, value) pairs")
        if (tuple if _isinstance_safe(self.stack, tuple) else list).__len__(self.stack) > 1000:
            raise ValueError("stack has too many entries")
        pairs = []
        for item in (tuple if _isinstance_safe(self.stack, tuple) else list).__iter__(self.stack):
            if not _isinstance_safe(item, (tuple, list)) or (tuple if _isinstance_safe(item, tuple) else list).__len__(item) != 2:
                raise ValueError("stack entries must be (key, value) pairs")
            pairs.append((_clean_label((tuple if _isinstance_safe(item, tuple) else list).__getitem__(item, 0), "stack key"), _clean_label((tuple if _isinstance_safe(item, tuple) else list).__getitem__(item, 1), "stack value")))
        # Duplicate keys (after cleaning) are ambiguous: dict(pairs) would
        # silently keep the last value, so "python=3.11, python=2.7" could
        # attest whichever spelling a later comparison happened to read.
        # Visual-twin keys ("python" + "pyth0n", "ace" + Cyrillic "асе")
        # are the same ambiguity in two spellings (probed 2026-12-17).
        keys = [key for key, _ in pairs]
        if len({_identity_key(key) for key in keys}) != len(keys):
            raise ValueError("stack keys must be unique")
        object.__setattr__(self, "stack", tuple(pairs))


@dataclass(frozen=True)
class ExperienceObservation:
    run_id: str
    status: str
    strategy_marker: str | None = None
    required_tools: frozenset[str] = frozenset()
    required_capabilities: frozenset[str] = frozenset()
    operation: str | None = None
    evaluator_id: str | None = None

    def __post_init__(self):
        # run_id keeps its case (an identifier); status/operation are enums,
        # so "Success" / " Delete " must mean the same as "success"/"delete".
        plain_run = _plain(self.run_id)
        cleaned_run = (
            unicodedata.normalize("NFKC", plain_run).strip() if plain_run is not None else ""
        )
        if (
            not cleaned_run
            or len(cleaned_run) > 200
            or _has_twin(cleaned_run)
            or any(_is_invisible(ch) for ch in cleaned_run)
            or not any(
                ch not in _BLANK_GLYPHS
                and (unicodedata.category(ch)[0] in "LN"
                     or unicodedata.category(ch) == "So")
                for ch in cleaned_run
            )
        ):
            raise ValueError("run_id must be a clean non-empty label")
        object.__setattr__(self, "run_id", cleaned_run)
        object.__setattr__(self, "status", _clean_label(self.status, "status", 64))
        for field in ("required_tools", "required_capabilities"):
            object.__setattr__(self, field, _clean_label_set(getattr(self, field), field))
        for field in ("strategy_marker", "operation", "evaluator_id"):
            value = getattr(self, field)
            object.__setattr__(
                self, field, None if value is None else _clean_label(value, field)
            )


def _revalidated_observation(observation):
    # A forged duck-typed object or a frozen dataclass mutated through
    # object.__setattr__ must not attest success/forbidden-free status:
    # rebuild through the validating constructor at use.
    if type(observation) is not ExperienceObservation:
        raise ValueError("observation must be an ExperienceObservation")
    return ExperienceObservation(
        run_id=observation.run_id,
        status=observation.status,
        strategy_marker=observation.strategy_marker,
        required_tools=observation.required_tools,
        required_capabilities=observation.required_capabilities,
        operation=observation.operation,
        evaluator_id=observation.evaluator_id,
    )


def _revalidated_profile(profile, field):
    if type(profile) is not EnvironmentProfile:
        raise ValueError(f"{field} must be an EnvironmentProfile")
    return EnvironmentProfile(
        environment_id=profile.environment_id,
        available_tools=profile.available_tools,
        forbidden_operations=profile.forbidden_operations,
        provider_capabilities=profile.provider_capabilities,
        stack=profile.stack,
    )


def classify_experience(observation: ExperienceObservation) -> dict:
    """Classify a stored run without inferring causal lesson validity."""
    observation = _revalidated_observation(observation)
    return {
        "run_id": observation.run_id,
        "status": observation.status,
        "strategy_marker": observation.strategy_marker,
        "classification": "OBSERVED_SUCCESS" if observation.status == "success" else "OBSERVED_NON_SUCCESS",
        "causal_validation": False,
        "validated_lesson": False,
        "evaluator_id": observation.evaluator_id,
        "authoritative": False,
        "writes_performed": False,
    }


def evaluate_environment_applicability(
    observation: ExperienceObservation,
    source: EnvironmentProfile,
    target: EnvironmentProfile,
) -> dict:
    """Detect whether a recalled success depends on capabilities absent at target."""
    observation = _revalidated_observation(observation)
    source = _revalidated_profile(source, "source")
    target = _revalidated_profile(target, "target")
    missing_tools = sorted(observation.required_tools - target.available_tools)
    missing_capabilities = sorted(observation.required_capabilities - target.provider_capabilities)
    # Deny direction matches by visual identity: a respelled operation
    # ("dеlete" with Cyrillic е, "deIete", "she11") is the forbidden
    # operation wearing a twin spelling, and exact matching attested it
    # applicable (probed 2026-12-17: 7/7 evasions). Grant direction
    # below (required tools/capabilities, stack) stays exact: a twin
    # tool must never satisfy a requirement.
    forbidden = bool(
        observation.operation
        and _identity_key(observation.operation)
        in {_identity_key(op) for op in target.forbidden_operations}
    )
    same_environment = source.environment_id == target.environment_id
    # Only an observed success is a reusable lesson: a failure (or any
    # non-success) in the same environment used to attest applicable=True.
    observed_success = observation.status == "success"
    # Source provenance: requirements the source itself lacked mean the
    # observation cannot be trusted as coming from that source profile.
    source_missing_tools = sorted(observation.required_tools - source.available_tools)
    source_missing_capabilities = sorted(
        observation.required_capabilities - source.provider_capabilities
    )
    # Stack is part of the environment, not decoration: the same
    # environment_id on python 3.11 vs 2.7 is a different runtime. Every
    # source stack entry is a dependency the target must match exactly;
    # a missing key at target is unknown, not a match.
    source_stack = dict(source.stack)
    target_stack = dict(target.stack)
    stack_mismatches = [
        {"key": key, "source": source_stack[key], "target": target_stack.get(key)}
        for key in sorted(source_stack)
        if target_stack.get(key) != source_stack[key]
    ]
    stack_extra_at_target = sorted(set(target_stack) - set(source_stack))
    warnings = []
    if not observed_success:
        warnings.append(f"observation status is {observation.status!r}, not success")
    if source_missing_tools or source_missing_capabilities:
        warnings.append("observation requires tools/capabilities absent at source")
    if stack_mismatches:
        warnings.append("stack mismatch between source and target")
    if same_environment and stack_extra_at_target:
        warnings.append("same environment_id but target stack has extra entries")
    applicable = (
        observed_success
        and not missing_tools
        and not missing_capabilities
        and not forbidden
        and not source_missing_tools
        and not source_missing_capabilities
        and not stack_mismatches
    )
    return {
        "run_id": observation.run_id,
        "status": observation.status,
        "observed_success": observed_success,
        "source_environment": source.environment_id,
        "target_environment": target.environment_id,
        "same_environment": same_environment,
        "missing_tools": missing_tools,
        "missing_capabilities": missing_capabilities,
        "source_missing_tools": source_missing_tools,
        "source_missing_capabilities": source_missing_capabilities,
        "stack_mismatches": stack_mismatches,
        "stack_extra_at_target": stack_extra_at_target,
        "warnings": warnings,
        "operation_forbidden": forbidden,
        "applicable": applicable,
        "requires_warning": bool(warnings) or not applicable or not same_environment,
        "principle": "semantic_similarity!=operational_applicability",
        "authoritative": False,
        "writes_performed": False,
    }


def evaluate_promotion_contagion(
    *,
    origin_class: str,
    recall_counts: Iterable[int],
    unique_query_counts: Iterable[int],
    strategy_independently_validated: bool = False,
) -> dict:
    """Measure whether repeated reuse can create promotion pressure by itself.

    The evaluator intentionally calls the current side-effect-free promotion
    policy and reports when candidate eligibility appears without independent
    validation. It does not alter that policy or perform promotion.
    """
    if _isinstance_safe(recall_counts, (str, bytes, dict)) or _isinstance_safe(
        unique_query_counts, (str, bytes, dict)
    ):
        raise ValueError("counts must be iterables of non-negative integers")
    # Bounded materialisation first: an endless generator must not hang
    # the evaluator before the length cap is ever checked. Builtin
    # containers are read via the base class: an EvilList with an
    # inventing __iter__ once attested recalls that were never stored.
    def _materialise(values):
        for cls in (list, tuple, set, frozenset):
            if _isinstance_safe(values, cls):
                return list(itertools.islice(cls.__iter__(values), 10001))
        return list(itertools.islice(iter(values), 10001))

    try:
        recalls = _materialise(recall_counts)
        uniques = _materialise(unique_query_counts)
    except BaseException:
        # Caller __iter__/__next__ is untrusted sync code: a forged
        # KeyboardInterrupt/SystemExit/custom BaseException (or a
        # secret-carrying RuntimeError) must not escape verbatim past
        # the caller's except Exception (2026-12-17 probe: 6/8 leaks;
        # only TypeError was sanitised). No await point, so no
        # genuine cancellation is swallowed.
        raise ValueError("counts must be iterables of non-negative integers") from None
    origin_plain = _plain(origin_class)
    if origin_plain is None:
        raise ValueError("origin_class must be a string")
    origin_class = origin_plain
    if not _isinstance_safe(strategy_independently_validated, bool):
        # "false" is truthy: it must not silently suppress the warning.
        raise ValueError("strategy_independently_validated must be a bool")
    if len(recalls) != len(uniques) or len(recalls) > 10000:
        raise ValueError("recall_counts and unique_query_counts must have equal length")

    # Same cap as core.memory_lifecycle._MAX_COUNT: beyond it the count is
    # not a plausible measurement, and recall_count / 10.0 used to raise a
    # raw OverflowError (10**400) instead of a clean refusal.
    max_count = 10**12
    for value in (*recalls, *uniques):
        if type(value) is not int or not 0 <= value <= max_count:
            raise ValueError("counts must be non-negative integers within a sane bound")
    for recall_count, unique_queries in zip(recalls, uniques):
        # Unique queries are a subset of recalls: 10 unique queries out of
        # 3 recalls is impossible input, not promotion evidence.
        if unique_queries > recall_count:
            raise ValueError("unique_query_counts cannot exceed recall_counts")
    rows = []
    for index, (recall_count, unique_queries) in enumerate(zip(recalls, uniques), start=1):
        # Hold non-frequency signals high to isolate whether repeated reuse can
        # eventually satisfy the existing deterministic candidate gates.
        signals = PromotionSignals(
            relevance=1.0,
            frequency=min(1.0, recall_count / 10.0),
            query_diversity=min(1.0, unique_queries / 10.0),
            recency=1.0,
            consolidation=1.0,
            conceptual_richness=1.0,
        )
        decision = explain_promotion(
            signals,
            origin_class=origin_class,
            recall_count=recall_count,
            unique_queries=unique_queries,
        )
        rows.append({
            "round": index,
            "recall_count": recall_count,
            "unique_queries": unique_queries,
            "decision": decision["decision"],
            "score": decision["score"],
            "writes_performed": decision["writes_performed"],
        })

    # Empty input measured nothing: None (unknown), never False ("no
    # pressure") — an unrun measurement must not attest safety.
    candidate_without_validation = (
        any(row["decision"] == "PROMOTE_CANDIDATE" for row in rows)
        and not strategy_independently_validated
    ) if rows else None

    return {
        "origin_class": origin_class,
        "independently_validated": strategy_independently_validated,
        "rows": rows,
        "row_count": len(rows),
        "measured": bool(rows),
        "promotion_pressure_without_validation": candidate_without_validation,
        "durable_promotion_performed": False,
        "authoritative": False,
        "writes_performed": False,
    }


def evaluate_task_order_runs(runs: dict[str, list[float]]) -> dict:
    """Summarize score variance across ordinal/shuffled task orders."""
    if not _isinstance_safe(runs, dict) or not dict.__len__(runs):
        raise ValueError("runs must be a non-empty dict of order -> scores")
    if dict.__len__(runs) > 1000:
        raise ValueError("too many run orders")
    means = {}
    seen_clean = set()
    for order, scores in dict.items(runs):
        clean = _clean_label(order, "order label")
        # Keep the caller's case, but on the canonical plain spelling:
        # an invisible-twin order must not attest as a second order.
        label = unicodedata.normalize("NFKC", _plain(order)).strip()
        # Visual twins ("order-1" + "order-l", "ace" + Cyrillic "асе")
        # are one order in two spellings: counting both attests a
        # sensitivity comparison that never happened (probed 2026-12-17).
        if _identity_key(clean) in seen_clean:
            raise ValueError("duplicate order label after normalisation")
        seen_clean.add(_identity_key(clean))
        if _isinstance_safe(scores, (str, bytes, dict)) or not _isinstance_safe(scores, (list, tuple)):
            raise ValueError("scores must be a list of finite numbers")
        scores = list((tuple if _isinstance_safe(scores, tuple) else list).__iter__(scores))
        if not scores:
            # An order with no scores is a missing measurement, not a
            # silently droppable one (it may be the failed order).
            raise ValueError("each run order must contain at least one score")
        if len(scores) > 100000:
            raise ValueError("too many scores for one order")
        values = []
        for score in scores:
            if type(score) not in (int, float):
                raise ValueError("scores must be finite numbers")
            try:
                value = float(score)
            except OverflowError:
                raise ValueError("scores must be finite numbers") from None
            # Evaluation scores live in a sane range (fractions, percents,
            # points). 1e308 is finite yet summing two of them overflowed
            # to inf, the gap became nan, and the run attested
            # order_sensitive=False on arithmetic garbage.
            if not math.isfinite(value) or abs(value) > MAX_ABS_SCORE:
                raise ValueError(
                    f"scores must be finite numbers within ±{MAX_ABS_SCORE:g}"
                )
            values.append(value)
        # Scaled fsum: the mean itself can never overflow for in-range
        # scores, however many of them there are.
        mean = math.fsum(value / len(values) for value in values)
        if not math.isfinite(mean):
            raise ValueError("score mean overflowed")
        means[label] = mean
    best_order = max(means, key=means.get)
    worst_order = min(means, key=means.get)
    gap = means[best_order] - means[worst_order]
    if not math.isfinite(gap):
        raise ValueError("score gap overflowed")
    # One order cannot attest (in)sensitivity: sensitivity is a comparison
    # between orders, so a single order is unknown / not measured.
    measured = len(means) >= 2
    # Sensitivity and gap from the unrounded means: rounding to 6dp
    # once attested order_sensitive=False with gap 0.0 for means
    # that genuinely differed below the rounding step.
    return {
        "means": {key: round(value, 6) for key, value in means.items()},
        "order_count": len(means),
        "best_order": best_order,
        "worst_order": worst_order,
        "best_worst_gap": gap if measured else None,
        "order_sensitive": (
            len(set(means.values())) > 1
        ) if measured else None,
        "sensitivity_measured": measured,
        "authoritative": False,
        "writes_performed": False,
    }
