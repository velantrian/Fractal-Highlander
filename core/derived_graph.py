"""Side-effect-free derived graph contracts for Fractal Memory.

These helpers model causal hypotheses, provenance, evidence topology and graph
analytics plans without mutating Graphiti/Neo4j. Derived analysis is never a
memory-authority write path.

Hardening notes (2026-12-15): a bare string used to be ingested per character
as a source/confounder list (``"episode-1"`` -> nine one-letter sources),
duplicates inflated the evidence list (repeat is not evidence), an episode
could sit on both sides of a hypothesis with the conflict invisible,
``SUPPORTED`` needed no supporting evidence at all, ``inf`` confidence scored
as perfect, whitespace made a self-loop look like two nodes, a claim could
support itself, and the GDS planner happily planned ``gds.graph.drop`` or an
algorithm string carrying Cypher punctuation.  Labels are now stripped,
control-free and capped; collections reject str/bytes/dict containers and are
deduplicated first-wins; conflicts are surfaced, never smoothed.

Second pass (2026-12-15): subclass forgery — a ConfidenceProfile subclass
overriding score() attested 1.0 from nothing, a str subclass lying in
strip()/lower() turned mode "mutate" into "stream" and a dirty id into a
clean one, a duck-typed hypothesis and a frozen profile mutated to inf
were trusted, case-variant twins ("Node-A"/"node-a", "E1"/"e1") dodged the
self-loop/self-derivation guards and double-counted evidence, a failing
source iterable leaked its raw error text, SUPPORTED stood even when its
only episode also contradicted it, and the GDS planner accepted
state-changing procedures that avoid the blocked words as whole segments
(gds.graph.project, gds.model.store, pageRankWrite).  Strings are rebuilt
plain from stored characters, exact types are required where behaviour is
trusted, confidence is rebuilt and revalidated, identifier identity is
casefolded, and GDS segments are split on camelCase too.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Iterable

from core.text_utils import is_mixed_script_identifier


class DerivedStatus(str, Enum):
    HYPOTHESIS = "HYPOTHESIS"
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    INCONCLUSIVE = "INCONCLUSIVE"


class EvidenceRelation(str, Enum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    REFINES = "REFINES"
    SUPERSEDES = "SUPERSEDES"


_MAX_LABEL_CHARS = 512
_MAX_ITEMS = 1000
# Duplicates are dropped, so the unique cap alone never bounds the scan: an
# endless (or 200k-long) stream of one repeated label was consumed whole.
_MAX_SCANNED = 10000


def _plain_str(value: object, field: str, max_raw: int) -> str:
    """Exact plain str from the real stored characters, bounded first.

    A str subclass can lie in strip()/lower()/__len__: mode "mutate"
    reported itself as "stream".  Rebuilding from the stored characters
    bypasses every override; the raw bound stops a multi-megabyte
    whitespace pad being scanned just to keep a short label.
    """
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    if str.__len__(value) > max_raw:
        raise ValueError(f"{field} exceeds {max_raw} characters")
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


def _label(
    value: object,
    field: str,
    *,
    max_chars: int = _MAX_LABEL_CHARS,
    identifier: bool = False,
) -> str:
    cleaned = _plain_str(value, field, max_chars + 1024).strip()
    if not cleaned:
        raise ValueError(f"{field} is required")
    if len(cleaned) > max_chars:
        raise ValueError(f"{field} exceeds {max_chars} characters")
    # Cc/Cf/Cs/Zl/Zp: bidi overrides, zero-width marks and lone surrogates
    # mint look-alike labels ("node" vs "node\u200b" bypassed the self-loop
    # guard) and surrogates cannot even be UTF-8 encoded downstream.
    if any(
        unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
        for ch in cleaned
    ):
        raise ValueError(f"{field} must not contain control or format characters")
    if identifier and (
        any(ch.isspace() for ch in cleaned) or is_mixed_script_identifier(cleaned)
    ):
        # Identifier fields only: a Cyrillic/Latin homoglyph mix renders as
        # an existing id yet compares different. Free labels stay free.
        raise ValueError(f"{field} must be a clean single-script identifier")
    return cleaned


def _safe_iterator(values: object, field: str):
    """Iterator that cannot inject entries or leak raw source errors.

    tuple/list/set subclasses get the unbound iterator over the real
    container (a lying __iter__ invented evidence the list never held);
    any other iterable is consumed defensively and a failure mid-stream
    becomes a clean ValueError, never the source's raw error text.
    """
    if isinstance(values, tuple):
        iterator = tuple.__iter__(values)
    elif isinstance(values, list):
        iterator = list.__iter__(values)
    elif isinstance(values, (set, frozenset)):
        iterator = set.__iter__(values) if isinstance(values, set) else frozenset.__iter__(values)
    else:
        try:
            iterator = iter(values)  # type: ignore[arg-type]
        except TypeError:
            raise ValueError(f"{field} must be a collection") from None

    def generate():
        while True:
            try:
                yield next(iterator)
            except StopIteration:
                return
            except ValueError:
                raise
            except Exception:
                raise ValueError(f"{field} could not be read") from None

    return generate()


def _label_list(values: object, field: str, *, identifier: bool = False) -> list[str]:
    """Validate a collection of labels; a bare string is one label, not many."""
    if values is None or isinstance(values, (str, bytes, dict)):
        raise ValueError(f"{field} must be a collection of strings, not a single value")
    result: list[str] = []
    seen: set[str] = set()
    scanned = 0
    for item in _safe_iterator(values, field):
        scanned += 1
        if scanned > _MAX_SCANNED:
            raise ValueError(f"{field} exceeds {_MAX_SCANNED} scanned entries")
        label = _label(item, field, identifier=identifier)
        # Identifier identity is casefolded: "E1"/"e1" is one episode
        # wearing two spellings, not two pieces of evidence.
        key = label.casefold() if identifier else label
        if key not in seen:  # repeat is not evidence
            seen.add(key)
            result.append(label)
            if len(result) > _MAX_ITEMS:
                raise ValueError(f"{field} exceeds {_MAX_ITEMS} entries")
    return result


@dataclass(frozen=True)
class ConfidenceProfile:
    source_quality: float = 0.0
    evidence_count: float = 0.0
    independence: float = 0.0
    recency: float = 0.0
    causal_strength: float = 0.0
    contradiction_penalty: float = 0.0

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            # Exact numeric types only: a float subclass lying in
            # __float__ scored 0.0 as a perfect component.
            if type(value) not in (int, float):
                raise ValueError(f"confidence {key} must be a real number")
            try:
                finite = math.isfinite(value)
            except OverflowError:  # 10**400 is finite mathematically, unusable here
                finite = False
            if not finite:
                # inf used to clamp to a perfect 1.0; NaN silently scored 0.
                raise ValueError(f"confidence {key} must be finite")

    def _validated_values(self) -> dict[str, float]:
        # Re-read stored fields and revalidate: a frozen profile mutated
        # via object.__setattr__ to inf/NaN must not clamp to perfect/0.
        stored = vars(self)
        values: dict[str, float] = {}
        for key in (
            "source_quality",
            "evidence_count",
            "independence",
            "recency",
            "causal_strength",
            "contradiction_penalty",
        ):
            value = stored.get(key)
            if type(value) not in (int, float):
                raise ValueError(f"confidence {key} must be a real number")
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"confidence {key} must be finite")
            values[key] = float(value)
        return values

    def normalized(self) -> dict[str, float]:
        return {
            key: min(1.0, max(0.0, value))
            for key, value in self._validated_values().items()
        }

    def score(self) -> float:
        # Unbound: a subclass overriding normalized() must not mint a score.
        values = ConfidenceProfile.normalized(self)
        positive = (
            values["source_quality"] * 0.24
            + values["evidence_count"] * 0.18
            + values["independence"] * 0.18
            + values["recency"] * 0.12
            + values["causal_strength"] * 0.28
        )
        penalty = values["contradiction_penalty"] * 0.35
        return round(max(0.0, min(1.0, positive - penalty)), 6)


@dataclass(frozen=True)
class CausalHypothesis:
    cause_id: str
    effect_id: str
    method: str
    confidence: ConfidenceProfile
    status: DerivedStatus = DerivedStatus.HYPOTHESIS
    lag: str | None = None
    confounders: tuple[str, ...] = ()
    supporting_episode_ids: tuple[str, ...] = ()
    contradicting_episode_ids: tuple[str, ...] = ()


def explain_causal_hypothesis(hypothesis: CausalHypothesis) -> dict:
    """Return a transparent causal-hypothesis representation with no writes."""
    # Exact type + stored fields: a duck-typed object or subclass property
    # must not supply fields the record never held.
    if type(hypothesis) is not CausalHypothesis:
        raise ValueError("hypothesis must be a CausalHypothesis")
    stored = vars(hypothesis)
    cause_id = _label(stored.get("cause_id"), "cause_id", identifier=True)
    effect_id = _label(stored.get("effect_id"), "effect_id", identifier=True)
    if cause_id.casefold() == effect_id.casefold():
        raise ValueError("cause_id and effect_id must differ")
    method = _label(stored.get("method"), "method")
    raw_confidence = stored.get("confidence")
    if type(raw_confidence) is not ConfidenceProfile:
        raise ValueError("confidence must be a ConfidenceProfile")
    # Rebuild exact and revalidate: mutated/non-finite fields fail here,
    # and no overridden score()/normalized() is ever consulted.
    confidence = ConfidenceProfile(**raw_confidence._validated_values())
    raw_status = stored.get("status")
    if type(raw_status) is DerivedStatus:
        status = raw_status
    elif isinstance(raw_status, str):
        plain_status = _plain_str(raw_status, "status", 64)
        try:
            status = DerivedStatus(plain_status.strip().upper())
        except ValueError:
            raise ValueError(f"unknown derived status: {plain_status!r}") from None
    else:
        raise ValueError("status must be a DerivedStatus")
    raw_lag = stored.get("lag")
    lag = None if raw_lag is None else _label(raw_lag, "lag")
    supporting = _label_list(stored.get("supporting_episode_ids"), "supporting_episode_ids", identifier=True)
    contradicting = _label_list(
        stored.get("contradicting_episode_ids"),
        "contradicting_episode_ids",
        identifier=True,
    )
    confounders = _label_list(stored.get("confounders"), "confounders")
    if any(
        item.casefold() in {cause_id.casefold(), effect_id.casefold()}
        for item in confounders
    ):
        raise ValueError("a cause or effect cannot be its own confounder")
    contradicting_folded = {item.casefold() for item in contradicting}
    supporting_folded = {item.casefold() for item in supporting}
    conflicts = [item for item in supporting if item.casefold() in contradicting_folded]
    # A settled status must be earned by evidence on its own side; a bare
    # SUPPORTED label with no supporting episode is a claim, not a result,
    # and an episode on both sides earns neither side.
    if status is DerivedStatus.SUPPORTED and not (
        supporting_folded - contradicting_folded
    ):
        raise ValueError(
            "SUPPORTED requires a supporting episode that does not also contradict"
        )
    if status is DerivedStatus.CONTRADICTED and not (
        contradicting_folded - supporting_folded
    ):
        raise ValueError(
            "CONTRADICTED requires a contradicting episode that does not also support"
        )

    return {
        "kind": "CAUSAL_HYPOTHESIS",
        "cause_id": cause_id,
        "effect_id": effect_id,
        "method": method,
        "status": status.value,
        "confidence": confidence.score(),
        "confidence_profile": confidence.normalized(),
        "lag": lag,
        "confounders": confounders,
        "supported_by": supporting,
        "contradicted_by": contradicting,
        "evidence_conflicts": conflicts,
        "authoritative_fact": False,
        "writes_performed": False,
    }


def build_provenance_lineage(
    *,
    derived_id: str,
    source_episode_ids: Iterable[str],
    activity: str,
    agent: str,
) -> dict:
    """Build a W3C-PROV-inspired lineage record without persisting it."""
    derived = _label(derived_id, "derived_id", identifier=True)
    sources = _label_list(source_episode_ids, "source_episode_ids", identifier=True)
    if not sources:
        raise ValueError("at least one source episode is required")
    if derived.casefold() in {item.casefold() for item in sources}:
        raise ValueError("a derived record cannot be derived from itself")
    return {
        "kind": "PROVENANCE_LINEAGE",
        "entity": derived,
        "wasDerivedFrom": sources,
        "wasGeneratedBy": _label(activity, "activity"),
        "wasAssociatedWith": _label(agent, "agent"),
        "writes_performed": False,
    }


def build_evidence_topology(
    *,
    claim_id: str,
    relations: Iterable[tuple[str | EvidenceRelation, str]],
) -> dict:
    """Normalize support/contradiction/refinement links for a derived claim."""
    claim = _label(claim_id, "claim_id", identifier=True)
    if relations is None or isinstance(relations, (str, bytes, dict)):
        raise ValueError("relations must be a collection of (relation, target_id) pairs")
    edges: list[dict] = []
    seen: set[tuple[str, str]] = set()
    by_target: dict[str, set[str]] = {}
    display_target: dict[str, str] = {}
    scanned = 0
    for entry in _safe_iterator(relations, "relations"):
        scanned += 1
        if scanned > _MAX_SCANNED:
            raise ValueError(f"relations exceeds {_MAX_SCANNED} scanned entries")
        if isinstance(entry, (str, bytes)) or not isinstance(entry, (tuple, list)):
            raise ValueError("each relation must be a (relation, target_id) pair")
        # Unbound len/getitem: a tuple subclass cannot report a pair it
        # does not really hold.
        raw_len = tuple.__len__(entry) if isinstance(entry, tuple) else list.__len__(entry)
        if raw_len != 2:
            raise ValueError("each relation must be a (relation, target_id) pair")
        getitem = tuple.__getitem__ if isinstance(entry, tuple) else list.__getitem__
        relation, target_id = getitem(entry, 0), getitem(entry, 1)
        if type(relation) is EvidenceRelation:
            rel = relation
        elif isinstance(relation, str):
            plain_relation = _plain_str(relation, "relation", 64)
            try:
                rel = EvidenceRelation(plain_relation.strip().upper())
            except ValueError:
                raise ValueError(f"unknown evidence relation: {plain_relation!r}") from None
        else:
            raise ValueError("relation must be an EvidenceRelation or its name")
        target = _label(target_id, "evidence target id", identifier=True)
        if target.casefold() == claim.casefold():
            raise ValueError("a claim cannot be evidence for itself")
        key = (rel.value, target.casefold())
        if key in seen:  # duplicate edge is not extra evidence
            continue
        seen.add(key)
        by_target.setdefault(target.casefold(), set()).add(rel.value)
        display_target.setdefault(target.casefold(), target)
        edges.append({"relation": rel.value, "target_id": target})
        if len(edges) > _MAX_ITEMS:
            raise ValueError(f"relations exceeds {_MAX_ITEMS} entries")
    conflicts = sorted(
        display_target[target]
        for target, rels in by_target.items()
        if "SUPPORTS" in rels and "CONTRADICTS" in rels
    )
    return {
        "kind": "EVIDENCE_TOPOLOGY",
        "claim_id": claim,
        "edges": edges,
        "evidence_conflicts": conflicts,
        "authoritative_fact": False,
        "writes_performed": False,
    }


ALLOWED_GDS_MODES = {"stream", "stats"}
BLOCKED_GDS_MODES = {"mutate", "write"}
_ALGORITHM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.\-]*$")
# A plan is read-side only: procedure names that create/drop/write graph state
# must not ride in through the algorithm field (e.g. gds.graph.drop).
_BLOCKED_ALGORITHM_SEGMENTS = {
    "drop",
    "write",
    "mutate",
    "delete",
    "create",
    "remove",
    "set",
    # State-changing GDS procedures that avoid the words above:
    # gds.graph.project(.cypher) creates a catalog projection,
    # gds.model.store/load/publish/train persist or load a model,
    # gds.graph.export / alpha.graph.generate materialise graph state.
    "project",
    "store",
    "export",
    "generate",
    "load",
    "train",
    "publish",
    "import",
    "save",
    "persist",
    "update",
    "cypher",
}


def plan_gds_analysis(
    *, algorithm: str, mode: str = "stream", projection: str = "ephemeral"
) -> dict:
    """Plan read-side Neo4j GDS analysis; writes/mutations are fail-closed."""
    plain_mode = _plain_str(mode, "GDS mode", 64)
    normalized_mode = plain_mode.strip().lower()
    if normalized_mode in BLOCKED_GDS_MODES:
        raise ValueError(
            "GDS mutate/write modes are not allowed by Fractal derived-analysis policy"
        )
    if normalized_mode not in ALLOWED_GDS_MODES:
        raise ValueError(f"unsupported GDS mode: {plain_mode!r}")
    name = _label(algorithm, "algorithm", max_chars=128)
    if not _ALGORITHM_RE.match(name):
        raise ValueError(f"unsupported GDS algorithm name: {name!r}")
    # Split camelCase too: pageRankWrite / graphDrop smuggled a blocked
    # word past the segment check as part of a longer segment.
    camel_split = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", ".", name)
    segments = {part.lower() for part in re.split(r"[.\-_]", camel_split) if part}
    if segments & _BLOCKED_ALGORITHM_SEGMENTS:
        raise ValueError(
            "GDS algorithm must be read-side; state-changing procedures are not allowed"
        )
    projection_name = _label(projection, "projection", max_chars=128, identifier=True)
    return {
        "kind": "GDS_ANALYSIS_PLAN",
        "algorithm": name,
        "mode": normalized_mode,
        "projection": projection_name,
        "ephemeral": projection_name.casefold() == "ephemeral",
        "results_authoritative": False,
        "writes_performed": False,
    }
