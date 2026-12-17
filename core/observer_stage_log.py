"""Structured Observer stage log (borrowed visible structure, 2026-12-16).

Velan asked to borrow the *visible* stage structure Qwen4-Max showed in
its thinking panel: not a free-form monologue, but a headed stage log
where each stage names what is being verified, which alternative is
being weighed, what evidence is sought, and when a direction is
committed or reversed -- with visible return loops (licensing,
experiment design, architecture) instead of a clean one-pass plan.

This module is that artefact for the external Observer: an append-only
journal of stage entries

    stage, topic, claim, hypothesis, check, alternative, evidence,
    dependencies, verdict, decision, falsifier, return_loop_reason,
    direction (open | committed | reversed), refutes

Honest boundaries:

* This is an *external* journal in the environment.  It is not prefix
  Observer tokens (those sit before the task under a causal mask and
  cannot see it), not memory inside model weights, and not evidence of
  consciousness or of learning.  It records reasoning so it can be
  audited, replayed and withdrawn -- nothing more.
* A verdict is a recorded judgement, not truth.  Every entry must name
  its falsifier: what observation would overturn it.
* Returning to a topic after leaving it (a return loop, as Qwen kept
  returning to licensing) must state ``return_loop_reason``; silent
  loops are refused.
* Refuting a premise withdraws every conclusion that depends on it,
  transitively, without deleting history (append-only, hash-chained).
* A decided verdict (supported/refuted) must cite evidence, a
  committed direction needs a supported verdict, and a new entry may
  not depend on a withdrawn/refuted stage.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from core.observer import _identity_key, _plain_id, _plain_tuple, _plain_visible
from core.text_utils import strict_json_float

EXPERIMENTAL = True

VERDICTS = {"open", "supported", "refuted", "unknown"}
DIRECTIONS = {"open", "committed", "reversed"}
_MAX_EVIDENCE = 64
_MAX_DEPENDENCIES = 256
_FIELDS = {
    "stage_id", "stage", "topic", "claim", "hypothesis", "check",
    "alternative", "evidence", "dependencies", "verdict", "decision",
    "falsifier", "return_loop_reason", "direction", "refutes",
}


def _required_text(value, name, max_chars=2_000):
    text = _plain_visible(value, max_chars)
    if not text:
        raise ValueError(f"{name} is required")
    return text


def _optional_text(value, name, max_chars=2_000):
    return _plain_visible(value, max_chars)


@dataclass(frozen=True)
class StageEntry:
    """One headed stage of visible reasoning, claim/check/decision form."""

    stage_id: str
    stage: str            # headed stage name, e.g. "Verify licensing terms"
    topic: str            # loop identity, e.g. "licensing"
    claim: str            # what is being asserted or examined
    check: str            # how it is being verified
    verdict: str          # open | supported | refuted | unknown
    decision: str         # what follows from the verdict
    falsifier: str        # what observation would overturn this entry
    hypothesis: str = ""
    alternative: str = ""  # the competing option being weighed
    evidence: tuple = ()
    dependencies: tuple = ()  # stage_ids this conclusion rests on
    return_loop_reason: str = ""
    direction: str = "open"   # open | committed | reversed
    refutes: str = ""         # stage_id this entry refutes, if any

    def __post_init__(self):
        object.__setattr__(self, "stage_id", _plain_id(self.stage_id))
        object.__setattr__(self, "stage", _required_text(self.stage, "stage", 500))
        object.__setattr__(self, "topic", _plain_id(self.topic))
        object.__setattr__(self, "claim", _required_text(self.claim, "claim"))
        object.__setattr__(self, "check", _required_text(self.check, "check"))
        verdict = _plain_visible(self.verdict, 64).casefold()
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {sorted(VERDICTS)}")
        object.__setattr__(self, "verdict", verdict)
        object.__setattr__(self, "decision",
                           _required_text(self.decision, "decision"))
        # The falsifier is the point of the borrowing: a stage that
        # cannot say what would overturn it is monologue, not a check.
        object.__setattr__(self, "falsifier",
                           _required_text(self.falsifier, "falsifier"))
        object.__setattr__(self, "hypothesis",
                           _optional_text(self.hypothesis, "hypothesis"))
        object.__setattr__(self, "alternative",
                           _optional_text(self.alternative, "alternative"))
        evidence = tuple(
            _required_text(item, "evidence item", 1_000)
            for item in _plain_tuple(self.evidence, _MAX_EVIDENCE))
        # Skeleton key, not casefold: a Cyrillic-look-alike twin of an
        # evidence item is the same attestation spelled twice, not a
        # second independent evidence item.
        if len({_identity_key(item) for item in evidence}) != len(evidence):
            raise ValueError("duplicate evidence items")
        # A decided verdict with no evidence is monologue attested as a
        # check; open/unknown may honestly have none yet.
        if verdict in {"supported", "refuted"} and not evidence:
            raise ValueError(
                f"verdict={verdict!r} requires at least one evidence item")
        object.__setattr__(self, "evidence", evidence)
        dependencies = tuple(
            _plain_id(dep)
            for dep in _plain_tuple(self.dependencies, _MAX_DEPENDENCIES))
        if len({_identity_key(d) for d in dependencies}) != len(dependencies):
            raise ValueError("duplicate dependencies")
        if _identity_key(self.stage_id) in {
                _identity_key(d) for d in dependencies}:
            raise ValueError("a stage cannot depend on itself")
        object.__setattr__(self, "dependencies", dependencies)
        object.__setattr__(
            self, "return_loop_reason",
            _optional_text(self.return_loop_reason, "return_loop_reason"))
        direction = _plain_visible(self.direction, 64).casefold()
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {sorted(DIRECTIONS)}")
        if direction == "reversed" and not self.return_loop_reason:
            raise ValueError(
                "a reversed direction must state return_loop_reason")
        # Committing a direction on an undecided or refuted claim
        # attests a decision the check did not reach.
        if direction == "committed" and verdict != "supported":
            raise ValueError(
                "direction='committed' requires verdict='supported'")
        object.__setattr__(self, "direction", direction)
        # Exact text boundary: a falsy non-str (0/False/[]/{}/None)
        # silently became "" -- a refutation attested as no refutation
        # (probed 2026-12-17).  A str subclass may also forge
        # __bool__, so emptiness reads the stored length, not truth.
        if not isinstance(self.refutes, str):
            raise ValueError("refutes must be text")
        refutes = _plain_id(self.refutes) if str.__len__(self.refutes) else ""
        if refutes and _identity_key(refutes) == _identity_key(self.stage_id):
            raise ValueError("a stage cannot refute itself")
        if refutes and verdict != "refuted":
            raise ValueError("an entry that refutes a stage needs "
                             "verdict='refuted'")
        if refutes and _identity_key(refutes) in {
                _identity_key(d) for d in dependencies}:
            raise ValueError(
                "a stage cannot depend on the premise it refutes")
        object.__setattr__(self, "refutes", refutes)

    def to_dict(self):
        return {
            "stage_id": self.stage_id,
            "stage": self.stage,
            "topic": self.topic,
            "claim": self.claim,
            "hypothesis": self.hypothesis,
            "check": self.check,
            "alternative": self.alternative,
            "evidence": list(self.evidence),
            "dependencies": list(self.dependencies),
            "verdict": self.verdict,
            "decision": self.decision,
            "falsifier": self.falsifier,
            "return_loop_reason": self.return_loop_reason,
            "direction": self.direction,
            "refutes": self.refutes,
        }

    @classmethod
    def from_dict(cls, data):
        if type(data) is not dict or set(data) != _FIELDS:
            raise ValueError("stage entry must have exactly the schema fields")
        return cls(
            stage_id=data["stage_id"], stage=data["stage"],
            topic=data["topic"], claim=data["claim"], check=data["check"],
            verdict=data["verdict"], decision=data["decision"],
            falsifier=data["falsifier"], hypothesis=data["hypothesis"],
            alternative=data["alternative"], evidence=data["evidence"],
            dependencies=data["dependencies"],
            return_loop_reason=data["return_loop_reason"],
            direction=data["direction"], refutes=data["refutes"])


# One journal line is schema-bounded (~145k stored chars worst case:
# 64 evidence x 1k + 256 dependencies x 256 + capped text fields);
# 2M chars leaves room for \\uXXXX escaping of every character while
# refusing an unbounded line before it is parsed (probed 2026-12-17).
_MAX_LINE_CHARS = 2_000_000


def _no_duplicate_keys(pairs):
    # json.loads is last-wins: a line carrying a forged first
    # "entry"/"hash" and the honest pair second validated against
    # the hash chain, while first-wins parsers and a human auditor
    # read the forged record -- the chain attested an ambiguous
    # line (probed 2026-12-17).  Refuse duplicates at every level.
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _refuse_constant(name):
    # NaN/Infinity are not JSON; json.loads accepts them by default.
    raise ValueError(f"non-JSON constant: {name}")


def _entry_hash(prev_hash, entry_dict):
    canonical = json.dumps(entry_dict, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
    return hashlib.sha256(
        (prev_hash + "\n" + canonical).encode("utf-8")).hexdigest()


class StageLog:
    """Append-only, hash-chained journal of StageEntry records.

    With ``path`` given, each append writes one JSON line
    ``{"prev_hash", "hash", "entry"}`` and never rewrites earlier
    lines; loading re-validates the whole chain and every rule, so a
    tampered or reordered journal is refused, not silently trusted.
    """

    def __init__(self, path=None):
        self._path = Path(path) if path is not None else None
        self._entries = []
        self._by_key = {}
        self._last_hash = ""
        if self._path is not None and self._path.exists():
            self._load()

    # -- reading -----------------------------------------------------
    @property
    def entries(self):
        return tuple(self._entries)

    def __len__(self):
        return len(self._entries)

    def get(self, stage_id):
        return self._by_key.get(_identity_key(_plain_id(stage_id)))

    def dependents(self, stage_id):
        """Stage ids that rest on ``stage_id``, transitively (DAG walk)."""
        root = _identity_key(_plain_id(stage_id))
        children = {}
        for entry in self._entries:
            for dep in entry.dependencies:
                children.setdefault(_identity_key(dep), []).append(entry)
        seen, stack = [], [root]
        visited = {root}
        while stack:
            current = stack.pop()
            for child in children.get(current, ()):
                key = _identity_key(child.stage_id)
                if key not in visited:
                    visited.add(key)
                    seen.append(child.stage_id)
                    stack.append(key)
        return tuple(seen)

    def withdrawn_ids(self):
        """Conclusions withdrawn because a premise they rest on was refuted.

        History is kept; withdrawal is a derived view.  The refuting
        entry itself is not withdrawn by its own refutation.
        """
        withdrawn = []
        seen = set()
        for entry in self._entries:
            # An entry whose own claim is refuted (and which refutes
            # nothing else) does not stand, nor do its dependents; a
            # refuting entry stands -- its verdict names its target.
            if entry.verdict == "refuted" and not entry.refutes:
                for dep_id in self.dependents(entry.stage_id):
                    key = _identity_key(dep_id)
                    if key not in seen:
                        seen.add(key)
                        withdrawn.append(dep_id)
                key = _identity_key(entry.stage_id)
                if key not in seen:
                    seen.add(key)
                    withdrawn.append(entry.stage_id)
            if entry.refutes:
                for dep_id in self.dependents(entry.refutes):
                    key = _identity_key(dep_id)
                    if key not in seen and key != _identity_key(entry.stage_id):
                        seen.add(key)
                        withdrawn.append(dep_id)
                # The refuted premise itself no longer stands either.
                key = _identity_key(entry.refutes)
                if key not in seen:
                    seen.add(key)
                    withdrawn.append(entry.refutes)
        return tuple(withdrawn)

    def standing_ids(self):
        withdrawn = {_identity_key(i) for i in self.withdrawn_ids()}
        return tuple(e.stage_id for e in self._entries
                     if _identity_key(e.stage_id) not in withdrawn)

    def return_loops(self):
        """Entries that returned to an earlier topic, with their reason."""
        return tuple(e for e in self._entries if e.return_loop_reason)

    # -- writing -----------------------------------------------------
    def append(self, entry):
        if type(entry) is not StageEntry:
            raise ValueError("entry must be exact StageEntry")
        # Rebuild from stored fields: a frozen entry mutated via
        # object.__setattr__ must not journal a forged verdict/falsifier.
        entry = StageEntry.from_dict(entry.to_dict())
        key = _identity_key(entry.stage_id)
        if key in self._by_key:
            raise ValueError(f"duplicate stage_id: {entry.stage_id}")
        withdrawn = {_identity_key(i) for i in self.withdrawn_ids()}
        for dep in entry.dependencies:
            if _identity_key(dep) not in self._by_key:
                raise ValueError(f"dependency on unknown stage: {dep}")
            # A new conclusion may not rest on a premise already
            # withdrawn/refuted: it could never stand, yet appending
            # it would journal it as a live stage.
            if _identity_key(dep) in withdrawn:
                raise ValueError(
                    f"dependency on withdrawn/refuted stage: {dep}")
        if entry.refutes and _identity_key(entry.refutes) not in self._by_key:
            raise ValueError(f"refutes unknown stage: {entry.refutes}")
        if entry.refutes:
            # The refuting entry stands by design, so it must not rest
            # on a conclusion that its own refutation withdraws --
            # otherwise it would stand on a withdrawn premise.
            doomed = {_identity_key(i)
                      for i in self.dependents(entry.refutes)}
            for dep in entry.dependencies:
                if _identity_key(dep) in doomed:
                    raise ValueError(
                        "refuting stage cannot depend on a conclusion "
                        f"its refutation withdraws: {dep}")
        # Return loop: topic seen before, but the previous entry was a
        # different topic -- we left and came back, as Qwen kept coming
        # back to licensing.  That return must say why.
        topic_key = _identity_key(entry.topic)
        seen_topic = any(_identity_key(e.topic) == topic_key
                         for e in self._entries)
        last_topic = (_identity_key(self._entries[-1].topic)
                      if self._entries else None)
        if seen_topic and last_topic != topic_key \
                and not entry.return_loop_reason:
            raise ValueError(
                "return to topic "
                f"{entry.topic!r} requires return_loop_reason")
        entry_hash = _entry_hash(self._last_hash, entry.to_dict())
        if self._path is not None:
            line = json.dumps(
                {"prev_hash": self._last_hash, "hash": entry_hash,
                 "entry": entry.to_dict()},
                ensure_ascii=False, sort_keys=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        self._entries.append(entry)
        self._by_key[key] = entry
        self._last_hash = entry_hash
        return entry

    def _load(self):
        prev_hash = ""
        # Stream line by line: read_text() held the whole journal in
        # memory before any cap could refuse an oversized line.
        with self._path.open(encoding="utf-8") as handle:
            lines = enumerate(handle, 1)
            for lineno, raw_line in lines:
                self._load_line(lineno, raw_line.rstrip("\r\n"), prev_hash)
                prev_hash = self._last_hash

    def _load_line(self, lineno, line, prev_hash):
        if len(line) > _MAX_LINE_CHARS:
            raise ValueError(f"stage log line {lineno}: line too long")
        if not line.strip():
            raise ValueError(f"stage log line {lineno}: blank line")
        try:
            record = json.loads(
                line, object_pairs_hook=_no_duplicate_keys,
                parse_constant=_refuse_constant,
                parse_float=strict_json_float)
        except ValueError as exc:
            raise ValueError(
                f"stage log line {lineno}: invalid JSON") from exc
        if type(record) is not dict or set(record) != {
                "prev_hash", "hash", "entry"}:
            raise ValueError(f"stage log line {lineno}: bad record")
        if record["prev_hash"] != prev_hash:
            raise ValueError(
                f"stage log line {lineno}: broken hash chain")
        entry = StageEntry.from_dict(record["entry"])
        if _entry_hash(prev_hash, entry.to_dict()) != record["hash"]:
            raise ValueError(
                f"stage log line {lineno}: hash mismatch (tampered?)")
        # Replay through append's rules without writing again.
        path, self._path = self._path, None
        try:
            self.append(entry)
        finally:
            self._path = path
