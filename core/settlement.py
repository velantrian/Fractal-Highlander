"""Manual settlement of an unsettled write (the only way to lift a pause caused by an unknown outcome).

A pause caused by a write whose outcome is unknown (core/late_writes.py) is lifted by a person,
never automatically, and only on evidence that the program can re-check:

``contained``  every UUID must be provably linked to THIS attempt:
    * attempt with a recorded episode UUID: the list must be exactly [that UUID];
    * attempt without one: the group alone proves nothing. The episode is linked only by what the
      attempt itself recorded before the call - the claim fingerprint (ingest) / the SHA-256 of the
      body (chat) - matched against the episode content, an episode created after the attempt
      began, in the attempt's group, not claimed by another attempt. Exactly one such candidate
      must exist (none: no link can be shown; several: ambiguous) and the list must equal it.
    If no link can be established the pause stays. Nothing is isolated on a refusal.
``no_write``   needs who decided (``decided_by``) and an independent basis (``basis_kind`` from a
    fixed list + ``evidence_ref``). "The node is absent now" is not a basis, and the decision is
    refused while any provable candidate exists, while the attempt has a recorded UUID, and for an
    attempt that recorded nothing to look for (legacy chat attempt).
Both: explicit group that matches the attempt, attempt in a state that can still be settled, and
old enough that a call still in flight is not mistaken for a lost one (SETTLEMENT_MIN_AGE_SECONDS).

Consistency (isolation, decision, audit) across failure, retry and concurrent callers:
  1. ONE statement under the erasure control lock re-verifies the attempt and the exact objects
     (group, content), isolates the episodes, writes the audit node (status ISOLATING) and claims
     the attempt for this decision (``settling_decision``). A different decision loses here.
  2. exposure marks (``mark_late_write``), idempotent.
  3. ONE statement under the lock settles the attempt and marks the audit COMMITTED.
A failure between 1 and 3 leaves the attempt unsettled (the pause holds), the audit ISOLATING and
the episodes isolated; repeating the same decision resumes, a different one is refused until
``cancel_pending_settlement``. Repeating a finished decision returns it (``already_settled``).
``explain_settlement`` rebuilds the basis from persistent data and re-checks it.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from uuid import uuid4

from core.erasure_guard import LOCK_ERASURE_CONTROL, ingest_erasure_relation, ingest_crosses_erasure
from core.late_writes import _rows
from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES, MODEL_SEPARATOR_BOX_LOOKALIKES,
    fingerprint, has_identifier_dot_lookalike,
    has_mixed_confusable_scripts,
    is_mixed_script_identifier,
    legacy_fingerprint, strict_json_float,
)

SETTLEMENT_MIN_AGE_SECONDS = 900
# Candidate scan bounds: the scan used to pull the full content of every
# episode in the group since the attempt (no LIMIT, per-episode cap only
# checked after transfer, every body hashed). Now the query itself is
# LIMITed with a sentinel row and substring-capped, and the total content
# is capped before hashing. Exceeding a bound is an explicit fail-closed
# refusal (CandidateScanTooLarge), never a silently truncated decision:
# an unscanned episode could be the provable candidate.
MAX_CANDIDATE_ROWS = 1000
MAX_CANDIDATE_CONTENT_CHARS = 16_000_000
MAX_CANDIDATE_EPISODE_CHARS = 1_000_000
# Stored link_proof is at most 100 bounded entries; a megabyte "proof"
# is corruption, not something to json-parse wholesale in explain.
MAX_LINK_PROOF_CHARS = 100_000
NO_WRITE_BASES = ("provider_request_log", "graphiti_transaction_log", "operator_attestation")


def _proof_no_dup_keys(pairs):
    # json.loads is last-wins: a stored proof carrying a forged first
    # "uuid"/"content_sha256" pair and an honest second pair verified
    # here while a first-wins auditor reads the forgery (probe
    # 2026-12-17, same class as observer_stage_log). Ambiguous proof
    # is corrupt proof, never attested.
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate key {key!r} in link_proof")
        obj[key] = value
    return obj


def _proof_no_constants(name):
    # NaN/Infinity are not JSON; json.loads accepts them by default.
    raise ValueError(f"non-JSON constant {name} in link_proof")


async def _checkpoint(name: str) -> None:  # test hook: fail/interleave between settlement steps
    return None


class CandidateScanTooLarge(RuntimeError):
    """Candidate scan exceeded its bound; settlement must fail closed."""


def _refuse(code: str, **extra) -> dict:
    return {"settled": False, "refused": code, **extra}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _exact_str(value, cap: int) -> str | None:
    """Exact plain str within cap; subclass strip/len/eq lies never pass.

    An EqStr kind/outcome/basis used to satisfy every membership check
    while its stored characters named something else, and a LyingStr
    decided_by was audited as the name its strip() invented.
    """
    if type(value) is not str or len(value) > cap:
        return None
    return value


# Glyphs that render blank but are not whitespace (same set as
# conversation_buffer/custom_entities/memory_doctor): "owner" + U+E000
# (Co), U+FDD0 (Cn), U+2800 braille blank or U+115F Hangul filler used
# to mint a visually identical twin key/group beside the real attempt,
# and an invisible-only decided_by/evidence_ref attested a decider and
# an evidence reference nobody can read.
_INVISIBLE_BLANKS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    # Egyptian full/half blank + null notehead (2026-12-16 probe).
    "\U00013441\U00013442\U0001d159")
# Invisible Mn modifiers twinned decided_by/evidence labels.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
_INVISIBLE_CATEGORIES = {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp", "Me"}
# Mc viramas + musical stems render as nothing after a base letter (same nine as
# authorship/read_receipts/conversation_buffer): "owner" + U+A9C0 minted
# an invisible twin key/group/decider beside the real attempt, while
# visible Mc vowel signs (Devanagari U+093F) stay legitimate.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_invisible(ch: str) -> bool:
    return (unicodedata.category(ch) in _INVISIBLE_CATEGORIES
            or ch in _INVISIBLE_BLANKS or ch in _FORMAT_MN
            or ch in _MC_VIRAMAS
            or "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef")


def _has_visible_base(text: str) -> bool:
    # Punctuation/symbols alone ("...", "---", "$") attested a phantom
    # key/group/decider/evidence nobody can inspect; a letter, digit or
    # pictograph (So, e.g. ☀) must be present. "$100"/"user-1" keep.
    return any(ch not in _INVISIBLE_BLANKS
               and (unicodedata.category(ch)[0] in "LN"
                    or unicodedata.category(ch) == "So") for ch in text)


def _clean_id(value, cap: int) -> str | None:
    """Exact identifier: NFKC-stable, compact, no invisible/homoglyph twins."""
    plain = _exact_str(value, cap)
    if plain is None or not plain or plain != plain.strip():
        return None
    if unicodedata.normalize("NFKC", plain) != plain:
        return None
    if any(ch.isspace() or _is_invisible(ch) for ch in plain):
        return None
    if not _has_visible_base(plain):
        return None
    if is_mixed_script_identifier(plain):
        return None
    # Path/bracket twins: erasure/authorship refuse / \ [] and the
    # central look-alike registry for the same group/user ids; a
    # "personal\u2044x" key/group here rendered as "personal/x" and
    # minted a twin attempt the erasure surface calls inert.
    if any(ch in "/\\[]" or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
        # Box/colon separator twins (central registries): render as
        # "velan|x"/"velan:x" yet keyed a parallel id beside it.
        or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
        or ch in IDENTIFIER_COLON_LOOKALIKES
        # Dash/underscore/apostrophe twins: "velan"+U+2010+"x" keyed a
        # parallel attempt/group beside "velan-x" (probed 2026-12-16);
        # honest ASCII "-"/"_"/"'" and native dot orthography stay.
        or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
           for ch in plain) or has_identifier_dot_lookalike(plain):
        return None
    return plain


def _clean_label(value, cap: int) -> str | None:
    """Human label (decided_by/evidence_ref): single line, stripped, exact.

    NFKC-stable too: an NFD/fullwidth/NBSP spelling of the decider or
    the evidence reference audited as a second, visually identical
    person/reference beside the real one. Refused, never canonicalised
    into the real name. A confusable-script mix inside one word
    ("V\\u0435lan" with a Cyrillic e) is the same twin: attribution
    labels are identity, not free text. Per token, so a bilingual
    two-word label ("Velan \\u0412\\u0435\\u043b\\u0430\\u043d") and
    pure single-script words stay legal.
    """
    plain = _exact_str(value, cap + 64)
    if plain is None:
        return None
    cleaned = plain.strip()
    if not cleaned or len(cleaned) > cap:
        return None
    if unicodedata.normalize("NFKC", cleaned) != cleaned:
        return None
    if any(has_mixed_confusable_scripts(token) for token in cleaned.split()):
        return None
    if any(_is_invisible(ch) for ch in cleaned):
        return None
    # Separator/dot twins in the decider/evidence label audit a second,
    # visually identical person/reference beside the honest "Anne-Marie"
    # / "O'Neil" spelling (probed 2026-12-16; identity person_name
    # already refuses them). Honest ASCII separators stay legal.
    if any(ch in IDENTIFIER_SEPARATOR_LOOKALIKES for ch in cleaned) \
            or has_identifier_dot_lookalike(cleaned):
        return None
    if not _has_visible_base(cleaned):
        return None
    return cleaned


# Visual-twin identity for episode UUIDs (same registries as
# Observer/access_gate/config/provenance): casefold alone let "l1"
# beside "I1", "O0"/"00", all-Cyrillic "асе" beside Latin "ace",
# "log1"/"logl" and "data_o"/"data_0" attest as two episodes in one
# settlement decision (probed 2026-12-16). Upper twins fold before
# casefold so В/B, Н/H, Т/T, Η/H, Μ/M, Ν/N, Ζ/Z survive. S/5, Z/2,
# B/8, rn/m, cl/d stay distinct; a single twin-shaped id stays valid.
_UUID_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_UUID_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_UUID_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _uuid_identity_key(value: str) -> str:
    return unicodedata.normalize("NFKC", value.translate(_UUID_SKELETON_UPPER)) \
        .translate(_UUID_SKELETON_UPPER).casefold() \
        .translate(_UUID_SKELETON).translate(_UUID_SAME_SCRIPT)


def _clean_uuids(value) -> list[str] | None:
    if type(value) not in (list, tuple) or len(value) > 100:
        return None
    items = list.__getitem__(value, slice(None)) if type(value) is list \
        else list(tuple.__getitem__(value, slice(None)))
    cleaned = [_clean_id(u, 200) for u in items]
    if any(u is None for u in cleaned):
        return None
    if len({_uuid_identity_key(u) for u in cleaned}) != len(cleaned):
        return None  # visual twins are one episode named twice, not two
    return cleaned


def decision_hash(kind, key, group_id, outcome, decided_by, basis_kind, evidence_ref, uuids) -> str:
    # Normalise exactly what is stored (decided_by/evidence_ref stripped):
    # a repeat typed with padding is the SAME decision and must return
    # already_settled, not a conflict. A bare string is not a uuid list
    # (it used to hash as its characters).
    if uuids is None:
        uuid_list = []
    else:
        uuid_list = _clean_uuids(uuids)
        if uuid_list is None:
            raise ValueError("uuids must be a list of strings")
    # kind/outcome are closed vocabularies and key/group_id must be the
    # exact clean identifiers that were settled: a stored audit naming
    # an invisible-twin group used to recompute to its own forged hash
    # in explain_settlement and verify as a real decision.
    # (is-None checks, not !=: an EqStr whose __eq__ always answers
    # True would make None != forged_key evaluate to False.)
    if type(kind) is not str or kind not in ("ingest", "chat") \
            or type(outcome) is not str or outcome not in ("no_write", "contained") \
            or _clean_id(key, 500) is None or _clean_id(group_id, 256) is None:
        raise ValueError("decision fields must be plain strings")
    if basis_kind is not None and _clean_id(basis_kind, 64) is None:
        raise ValueError("decision fields must be plain strings")
    by = _clean_label(decided_by, 200) if decided_by is not None else None
    if decided_by is not None and by is None:
        raise ValueError("decision fields must be plain strings")
    # Exact type first: a falsy non-str (0/False/[]/{}) used to hash as
    # the empty reference, so a corrupt stored audit recomputed clean.
    if evidence_ref is None or (type(evidence_ref) is str and evidence_ref == ""):
        ref = ""
    else:
        ref = _clean_label(evidence_ref, 500)
        if ref is None:
            raise ValueError("decision fields must be plain strings")
    return _sha(json.dumps([kind, key, group_id, outcome, by, basis_kind or "", ref,
                            sorted(uuid_list)], ensure_ascii=True))


_ATTEMPT = {
    "ingest": """MATCH (x:FractalIngestClaim {claim_key:$k})
        RETURN x.group_id AS group_id, x.state AS state, x.fingerprint AS proof_key, x.episode_uuid AS recorded,
               toString(x.write_attempted_at) AS since, x.write_attempted_at IS NOT NULL AS attempted,
               x.late_settled_at IS NOT NULL AS settled, x.settling_audit AS audit, x.settling_decision AS dh,
               coalesce(x.erasure_revision,0) AS rev,
               x.recall_receipt_id AS recall_receipt_id,
               coalesce(x.recall_receipt_revision,x.erasure_revision,0) AS recall_revision,
               x.write_attempted_at < datetime() - duration({seconds:$age}) AS old_enough""",
    "chat": """MATCH (x:FractalChatWriteAttempt {attempt_id:$k})
        RETURN x.group_id AS group_id, x.state AS state, x.body_sha256 AS proof_key, x.episode_uuid AS recorded,
               toString(x.started_at) AS since, true AS attempted,
               x.state <> 'OPEN' AS settled, x.settling_audit AS audit, x.settling_decision AS dh,
               coalesce(x.erasure_revision,0) AS rev,
               x.started_at < datetime() - duration({seconds:$age}) AS old_enough""",
}
_OPEN_INGEST = ("x.state IN ['PENDING','RECONCILIATION_REQUIRED'] AND x.write_attempted_at IS NOT NULL "
                "AND x.late_settled_at IS NULL AND x.write_attempted_at < datetime() - duration({seconds:$age})")
_OPEN_CHAT = "x.state = 'OPEN' AND x.started_at < datetime() - duration({seconds:$age})"
_MATCH = {"ingest": ("(x:FractalIngestClaim {claim_key:$key})", _OPEN_INGEST),
          "chat": ("(x:FractalChatWriteAttempt {attempt_id:$key})", _OPEN_CHAT)}


async def _load(graphiti, kind: str, key: str) -> dict | None:
    rows = await _rows(graphiti, _ATTEMPT[kind], k=key, age=SETTLEMENT_MIN_AGE_SECONDS)
    if len(rows) != 1 or type(rows[0]) is not dict:
        return None
    a = rows[0]
    # Driver-row values are evidence: an EqStr state/group or a truthy
    # non-bool settled/old_enough must not attest a settlement.
    for field, cap in (("group_id", 256), ("state", 64), ("proof_key", 512),
                       ("recorded", 200), ("since", 64), ("audit", 200), ("dh", 128)):
        v = a.get(field)
        if v is not None and _exact_str(v, cap) is None:
            return None
    for field in ("attempted", "settled", "old_enough"):
        if type(a.get(field)) is not bool:
            return None
    if type(a.get("rev")) is not int or not 0 <= a["rev"] <= 10 ** 12:
        return None
    a["valid_state"] = (a["state"] in ("PENDING", "RECONCILIATION_REQUIRED") and a["attempted"] and not a["settled"]
                        if kind == "ingest" else a["state"] == "OPEN")
    return a


async def _candidates(graphiti, kind: str, key: str, att: dict) -> list[dict]:
    """Episodes provably linked to the attempt by what the attempt recorded itself.

    Bounded scan (see MAX_CANDIDATE_*): LIMIT with a sentinel row and a
    substring cap in the query itself, total content capped before any
    hashing. Overflow raises CandidateScanTooLarge -- callers turn it
    into an explicit refusal / unverified basis, never into "no
    candidate" from a truncated prefix.
    """
    if not att["proof_key"] or not att["since"]:
        return []
    rows = await _rows(graphiti, """
        MATCH (e:Episodic {group_id:$g}) WHERE e.created_at >= datetime($since)
          AND NOT EXISTS { MATCH (o:FractalIngestClaim) WHERE o.episode_uuid = e.uuid AND o.claim_key <> $own_key }
          AND NOT EXISTS { MATCH (o:FractalChatWriteAttempt) WHERE o.episode_uuid = e.uuid AND o.attempt_id <> $own_key }
        RETURN e.uuid AS uuid,
               substring(coalesce(e.content,''), 0, $content_cap) AS content,
               size(coalesce(e.content,'')) AS content_size,
               toString(e.created_at) AS created_at
        ORDER BY e.created_at, e.uuid
        LIMIT $row_limit""",
        g=att["group_id"], since=att["since"], own_key=key,
        content_cap=MAX_CANDIDATE_EPISODE_CHARS + 1,
        row_limit=MAX_CANDIDATE_ROWS + 1)
    if len(rows) > MAX_CANDIDATE_ROWS:
        raise CandidateScanTooLarge(
            f"candidate scan exceeds {MAX_CANDIDATE_ROWS} episodes")
    out = []
    total_chars = 0
    for r in rows:
        if type(r) is not dict or _clean_id(r.get("uuid"), 200) is None:
            continue
        text = r.get("content")
        if type(text) is not str or type(att["proof_key"]) is not str:
            continue  # hand-edited non-text content proves nothing
        size = r.get("content_size")
        if size is not None and (type(size) is not int or size < 0
                                 or size > MAX_CANDIDATE_EPISODE_CHARS
                                 or len(text) != size):
            # Oversized (substring-truncated) or inconsistent content:
            # this episode could be the candidate, so skipping it would
            # silently truncate the decision. Fail closed.
            raise CandidateScanTooLarge(
                "candidate episode content exceeds scan bound")
        if len(text) > MAX_CANDIDATE_EPISODE_CHARS:
            raise CandidateScanTooLarge(
                "candidate episode content exceeds scan bound")
        total_chars += len(text)
        if total_chars > MAX_CANDIDATE_CONTENT_CHARS:
            raise CandidateScanTooLarge(
                f"candidate content exceeds {MAX_CANDIDATE_CONTENT_CHARS} chars")
        linked = (att["proof_key"] in {fingerprint(text), legacy_fingerprint(text)}
                  if kind == "ingest" else _sha(text) == att["proof_key"])
        if linked:
            out.append(r)
    return out


async def _validate_contained(graphiti, kind, key, group_id, uuids, att):
    uuids = _clean_uuids(uuids)
    if not uuids:
        return _refuse("bad_uuid_list"), None
    # One batched lookup for the whole list (was one query per uuid).
    rows = await _rows(graphiti, "MATCH (e:Episodic) WHERE e.uuid IN $uuids "
                                 "RETURN e.uuid AS u, e.group_id AS g, coalesce(e.content,'') AS c, "
                                 "toString(e.created_at) AS ts", uuids=uuids)
    nodes = {}
    for row in rows:
        if type(row) is not dict or type(row.get("u")) is not str or row["u"] not in uuids:
            return _refuse("uuid_lookup_invalid"), None
        if row["u"] in nodes:
            return _refuse("uuid_not_unique"), None
        nodes[row["u"]] = row
    for u in uuids:
        if u not in nodes:
            return _refuse("uuid_missing"), None
        if type(nodes[u].get("g")) is not str or nodes[u]["g"] != group_id:
            return _refuse("uuid_foreign_group"), None
        if type(nodes[u].get("c")) is not str or len(nodes[u]["c"]) > 1_000_000:
            return _refuse("uuid_content_invalid"), None
        if nodes[u].get("ts") is not None and _exact_str(nodes[u]["ts"], 64) is None:
            return _refuse("uuid_lookup_invalid"), None
    if att["recorded"]:
        expected, basis = {att["recorded"]}, "recorded_uuid"
    else:
        try:
            cands = await _candidates(graphiti, kind, key, att)
        except CandidateScanTooLarge:
            return _refuse("candidate_scan_too_large"), None
        if not cands:
            return _refuse("no_provable_link"), None
        if len(cands) > 1:
            return _refuse("ambiguous_candidates", candidates=len(cands)), None
        expected, basis = {cands[0]["uuid"]}, "content_fingerprint_after_attempt"
    if set(uuids) != expected:
        return _refuse("list_mismatch"), None
    proof = [{"uuid": u, "basis": basis, "content_sha256": _sha(nodes[u]["c"]), "created_at": nodes[u]["ts"],
              "attempt_proof_key": att["proof_key"], "attempt_since": att["since"]} for u in uuids]
    return None, {"proof": proof, "contents": {u: nodes[u]["c"] for u in uuids}}


async def settle_unsettled_write(graphiti, *, kind: str, key: str, group_id: str | None, outcome: str,
                                 decided_by: str | None, episode_uuids: list[str] | None = None,
                                 basis_kind: str | None = None, evidence_ref: str | None = None) -> dict:
    if type(kind) is not str or kind not in ("ingest", "chat") \
            or type(outcome) is not str or outcome not in ("no_write", "contained"):
        return _refuse("bad_request")
    key = _clean_id(key, 500)
    if key is None:
        return _refuse("bad_request")
    # Validate element shape BEFORE decision_hash: a non-str element used
    # to crash with ValueError instead of an honest refusal, before any query.
    uuids = _clean_uuids(episode_uuids) if episode_uuids is not None else []
    if uuids is None:
        return _refuse("bad_uuid_list")
    group_id = _clean_id(group_id, 256)
    if group_id is None:
        return _refuse("group_required")
    decided_by = _clean_label(decided_by, 200)
    if decided_by is None:
        return _refuse("decided_by_required")
    if basis_kind is not None and _clean_id(basis_kind, 64) is None:
        return _refuse("bad_request")
    if evidence_ref is not None:
        evidence_ref = _clean_label(evidence_ref, 500)
        if evidence_ref is None:
            return _refuse("bad_request")
    dh = decision_hash(kind, key, group_id, outcome, decided_by, basis_kind, evidence_ref, uuids)
    att = await _load(graphiti, kind, key)
    if att is None:
        return _refuse("unknown_attempt")
    if att["group_id"] != group_id:
        return _refuse("group_mismatch")
    if att["settled"]:                                      # a repeat of the finished decision is not an error
        if att["dh"] == dh:
            return {"settled": True, "already_settled": True, "outcome": outcome, "audit_id": att["audit"],
                    "events_still_open": []}
        return _refuse("already_settled", audit_id=att["audit"])
    if not att["valid_state"]:
        return _refuse("attempt_not_open", state=att["state"])
    if att["dh"] and att["dh"] != dh:
        return _refuse("settlement_decision_conflict", audit_id=att["audit"])
    if not att["old_enough"]:
        return _refuse("attempt_too_recent", min_age_seconds=SETTLEMENT_MIN_AGE_SECONDS)

    contents, proof = {}, []
    if outcome == "contained":
        refusal, found = await _validate_contained(graphiti, kind, key, group_id, uuids, att)
        if refusal:
            return refusal
        contents, proof = found["contents"], found["proof"]
        if att.get("recall_receipt_id") is not None:
            # A stale edit is not an erasure. Existing event-based rebuild
            # cannot contain its graph until a real owner-authorized erasure
            # provides a durable scope, so retain the claim rather than fake it.
            events = await _rows(graphiti, f"""
                MATCH (c:FractalIngestClaim {{claim_key:$k}})
                MATCH (t:FractalErasure) WHERE {ingest_crosses_erasure()}
                WITH t, {ingest_erasure_relation()} AS relation
                RETURN count(t) AS n,
                       count(CASE WHEN relation='UNKNOWN' OR coalesce(t.status,'PENDING_SCOPE')='PENDING_SCOPE'
                                  THEN 1 END) AS uncertain""", k=key)
            if len(events) != 1 or type(events[0]) is not dict \
                    or type(events[0].get("n")) is not int or type(events[0].get("uncertain")) is not int \
                    or not 0 <= events[0]["uncertain"] <= events[0]["n"] <= 10 ** 12:
                return _refuse("recall_containment_uncertain")
            if events[0]["uncertain"]:
                return _refuse("recall_containment_uncertain")
            if not events[0]["n"]:
                return _refuse("recall_containment_requires_erasure")
    else:
        if uuids:
            return _refuse("bad_uuid_list")
        if basis_kind not in NO_WRITE_BASES:
            return _refuse("basis_not_independent", allowed=list(NO_WRITE_BASES))
        if type(evidence_ref) is not str or len(evidence_ref.strip()) < 8 or len(evidence_ref) > 500:
            return _refuse("evidence_ref_required")
        if att["recorded"]:
            return _refuse("recorded_episode_exists")
        if not att["proof_key"]:
            return _refuse("attempt_recorded_nothing_to_check")
        try:
            candidates = await _candidates(graphiti, kind, key, att)
        except CandidateScanTooLarge:
            return _refuse("candidate_scan_too_large")
        if candidates:
            return _refuse("matching_episode_exists")

    await _checkpoint("before_claim")
    match, open_where = _MATCH[kind]
    rows = await _rows(graphiti, LOCK_ERASURE_CONTROL + f"""
        MATCH {match}
        WHERE x.group_id=$g AND {open_where} AND (x.settling_decision IS NULL OR x.settling_decision=$dh)
        OPTIONAL MATCH (e:Episodic) WHERE e.uuid IN $uuids
        WITH x, collect(e) AS eps
        WHERE size(eps) = size($uuids) AND all(e IN eps WHERE e.group_id=$g AND coalesce(e.content,'') = $contents[e.uuid])
        FOREACH (e IN eps | SET e.erasure_quarantined = true)
        WITH x, coalesce(x.settling_audit, $audit_id) AS aid
        MERGE (a:FractalSettlementAudit {{audit_id:aid}})
          ON CREATE SET a.kind=$kind, a.attempt_key=$key, a.group_id=$g, a.outcome=$outcome, a.decided_by=$by,
              a.basis_kind=$basis, a.evidence_ref=$ref, a.episode_uuids=$uuids, a.link_proof=$proof,
              a.decision_hash=$dh, a.status='ISOLATING', a.created_at=datetime(),
              a.attempt_erasure_revision=coalesce(x.erasure_revision,0)
        SET x.settling_audit=aid, x.settling_decision=$dh
        RETURN aid AS audit_id""", key=key, g=group_id, age=SETTLEMENT_MIN_AGE_SECONDS, dh=dh, uuids=uuids,
        contents=contents, audit_id=str(uuid4()), kind=kind, outcome=outcome, by=decided_by.strip(),
        basis=basis_kind, ref=evidence_ref.strip() if type(evidence_ref) is str else None,
        proof=json.dumps(proof, sort_keys=True))
    if len(rows) != 1:
        now = await _load(graphiti, kind, key)
        if now and now["settled"] and now["dh"] == dh:
            return {"settled": True, "already_settled": True, "outcome": outcome, "audit_id": now["audit"],
                    "events_still_open": []}
        if now and now["dh"] and now["dh"] != dh:
            return _refuse("settlement_decision_conflict", audit_id=now["audit"])
        return _refuse("changed_during_settlement")
    audit_id = rows[0].get("audit_id") if type(rows[0]) is dict else None
    if _clean_id(audit_id, 200) is None:
        return _refuse("changed_during_settlement")

    marked_events = []
    receipt_guard = ""
    if outcome == "contained":
        from core.erasure_scope import mark_late_write
        receipt = att.get("recall_receipt_id") is not None
        marked = await mark_late_write(graphiti, group_id, att["rev"], uuids,
                                       any_group=(kind == "chat"), ingest_claim_key=key if kind == "ingest" else None)
        marked_events = marked["events"]
        if receipt:
            if not marked_events:
                return _refuse("recall_containment_requires_erasure")
            # A new erasure or incomplete scope can appear between marking and
            # settling. Re-evaluate the exact same relation under the commit lock.
            # A retry may add marks; it may never lift an unresolved hold.
            receipt_guard = f"""AND NOT EXISTS {{
                MATCH (t:FractalErasure) WHERE {ingest_crosses_erasure("x", "t")}
                AND ({ingest_erasure_relation("x", "t")} <> 'RELATED'
                     OR coalesce(t.status,'PENDING_SCOPE')='PENDING_SCOPE'
                     OR NOT t.event_id IN $marked_events)
            }}"""
    await _checkpoint("after_isolation")

    done = await _rows(graphiti, LOCK_ERASURE_CONTROL + f"""
        MATCH {match} WHERE x.settling_audit=$aid AND x.settling_decision=$dh
          AND coalesce(x.late_settled_at, null) IS NULL AND coalesce(x.state,'') <> 'SETTLED'
          {receipt_guard}
        SET x.late_settled_at=datetime(), x.late_settlement=$outcome, x.settled_by=$by
            {", x.state='SETTLED', x.settled_at=datetime()" if kind == "chat" else ""}
        WITH x MATCH (a:FractalSettlementAudit {{audit_id:$aid}})
        SET a.status='COMMITTED', a.committed_at=datetime()
        RETURN a.audit_id AS id""", key=key, aid=audit_id, dh=dh, outcome=outcome, by=decided_by.strip(),
        marked_events=marked_events)
    already = len(done) != 1
    if already:
        now = await _load(graphiti, kind, key)
        if not (now and now["settled"] and now["dh"] == dh):
            return _refuse("changed_during_settlement")
    from core.erasure_scope import _close_event
    still_open = []
    for ev in await _rows(graphiti, "MATCH (t:FractalErasure) WHERE t.status = 'SCOPED' RETURN t.event_id AS e"):
        event_id = _clean_id(ev.get("e"), 512) if type(ev) is dict else None
        if event_id is None or await _close_event(graphiti, event_id, event_id + ":") != "RESOLVED":
            still_open.append(event_id)
    return {"settled": True, "already_settled": already, "outcome": outcome, "audit_id": audit_id,
            "events_still_open": still_open}


async def cancel_pending_settlement(graphiti, *, kind: str, key: str, cancelled_by: str) -> dict:
    """Release an attempt claimed by a decision that never finished. Isolation already done stays."""
    key = _clean_id(key, 500)
    cancelled_by = _clean_label(cancelled_by, 200)
    if type(kind) is not str or kind not in ("ingest", "chat") or key is None or cancelled_by is None:
        return _refuse("bad_request")
    match, open_where = _MATCH[kind]
    rows = await _rows(graphiti, LOCK_ERASURE_CONTROL + f"""
        MATCH {match} WHERE x.settling_audit IS NOT NULL AND {open_where}
        WITH x, x.settling_audit AS aid
        MATCH (a:FractalSettlementAudit {{audit_id:aid, status:'ISOLATING'}})
        SET a.status='CANCELLED', a.cancelled_by=$by, a.cancelled_at=datetime(),
            x.settling_audit=null, x.settling_decision=null
        RETURN aid""", key=key, age=0, by=cancelled_by)
    return {"cancelled": len(rows) == 1}



# Audit fields explain may echo, with the caps they were written under.
# Verbatim properties(a) echoed a 1M-char forged decided_by/evidence_ref
# (and any invented extra field) straight to the caller (probed
# 2026-12-16); unknown fields are dropped, oversized/wrong-type values
# echo as None -- the basis check above already fails such an audit.
_AUDIT_ECHO_CAPS = {
    "audit_id": 200, "kind": 16, "attempt_key": 500, "group_id": 256,
    "outcome": 32, "status": 32, "decided_by": 200, "basis_kind": 64,
    "evidence_ref": 500, "decision_hash": 128, "cancelled_by": 200,
    "created_at": 64, "committed_at": 64, "cancelled_at": 64,
}


def _audit_echo(a: dict, uuids: list) -> dict:
    echo = {}
    for field, cap in _AUDIT_ECHO_CAPS.items():
        if field not in a:
            continue
        value = a[field]
        if field in ("created_at", "committed_at", "cancelled_at") \
                and value is not None and type(value) is not str:
            # Driver datetime; capped below. A hostile __str__ raising
            # BaseException+secret used to escape this read-only echo
            # (sync call, no await point: no genuine cancellation).
            try:
                value = str(value)
            except BaseException:  # noqa: BLE001 - corrupt audit value
                value = None
        echo[field] = value if _exact_str(value, cap) is not None else None
    if "episode_uuids" in a:
        echo["episode_uuids"] = uuids if _clean_uuids(a["episode_uuids"]) is not None else None
    if "attempt_erasure_revision" in a:
        rev = a["attempt_erasure_revision"]
        echo["attempt_erasure_revision"] = rev if type(rev) is int \
            and 0 <= rev <= 10 ** 12 else None
    return echo


async def explain_settlement(graphiti, *, kind: str, key: str) -> dict:
    """Rebuild the basis of a decision from persistent data and re-check it (read-only).

    ``basis_verified`` is True only for the audit the settled attempt itself
    points at (settling_audit + settling_decision), with status COMMITTED, a
    known outcome, a decision_hash that recomputes from the stored fields,
    and proof that still holds against live content. An empty proof, a
    CANCELLED/ISOLATING audit, an unknown outcome, a proof list that does not
    match episode_uuids, or a missing/None proof key verify NOTHING (they
    used to return True). Corrupt audits never crash this read-only path.
    """
    key = _clean_id(key, 500)
    if type(kind) is not str or kind not in ("ingest", "chat") or key is None:
        return {"attempt_found": False, "audits": [], "basis_verified": None,
                "refused": "bad_request"}
    att = await _load(graphiti, kind, key)
    audits = await _rows(graphiti, "MATCH (a:FractalSettlementAudit {kind:$k, attempt_key:$key}) "
                                   "RETURN properties(a) AS a ORDER BY a.created_at, a.audit_id LIMIT 51",
                         k=kind, key=key)
    truncated = len(audits) > 50
    examined = audits[:50]
    # The audit the settled attempt points at is the decisive one: older
    # history must not crowd it out of the examined window, or a valid
    # basis reads as disproven without ever being looked at. Reuse the
    # probe row when it is already fetched; otherwise look it up by the
    # pointer directly (same 51-row bound).
    pointed = att.get("audit") if att is not None else None
    # Exact-str audit_id before ==: a hostile __eq__ on the driver value
    # raised BaseException+secret out of this read-only path (probe
    # 2026-12-17); same guard for outcome/basis_kind/decision_hash/
    # group_id comparisons and proof-uuid sorting below.
    if pointed is not None and _clean_id(pointed, 200) is not None and not any(
            type(row) is dict and type(row.get("a")) is dict
            and type(row["a"].get("audit_id")) is str
            and row["a"]["audit_id"] == pointed for row in examined):
        extra = [row for row in audits[50:]
                 if type(row) is dict and type(row.get("a")) is dict
                 and type(row["a"].get("audit_id")) is str
                 and row["a"]["audit_id"] == pointed]
        if not extra:
            extra = await _rows(
                graphiti,
                "MATCH (a:FractalSettlementAudit {kind:$k, attempt_key:$key, audit_id:$aid}) "
                "RETURN properties(a) AS a ORDER BY a.created_at, a.audit_id LIMIT 51",
                k=kind, key=key, aid=pointed)
        examined = examined + extra[:51]
    audits = examined
    out = {"attempt_found": att is not None, "audits": [], "basis_verified": None}
    if truncated:
        out["audits_truncated"] = True
    verified = False
    for row in audits:
        a = row.get("a") if type(row) is dict else None
        if type(a) is not dict:
            continue
        checks = []
        audit_ok = True
        raw_proof = a.get("link_proof")
        if raw_proof is not None and (type(raw_proof) is not str
                                      or len(raw_proof) > MAX_LINK_PROOF_CHARS):
            proof = None  # corrupt/oversized: never parse it wholesale
        else:
            try:
                proof = json.loads(raw_proof or "[]",
                                   object_pairs_hook=_proof_no_dup_keys,
                                   parse_constant=_proof_no_constants,
                                   parse_float=strict_json_float)
            except (TypeError, ValueError):
                proof = None
        if type(proof) is not list or len(proof) > 100:
            checks.append({"link_proof_corrupt": True})
            audit_ok = False
            proof = []
        outcome = a.get("outcome")
        if type(outcome) is not str:
            outcome = None  # later == must never consult a hostile __eq__
        uuids = a.get("episode_uuids")
        if type(outcome) is not str or outcome not in ("contained", "no_write") \
                or type(a.get("status")) is not str or a["status"] != "COMMITTED":
            audit_ok = False
        uuids = _clean_uuids(uuids)
        if uuids is None:
            audit_ok = False
            uuids = []
        if att is None or not att.get("settled") or _clean_id(a.get("audit_id"), 200) is None \
                or att.get("audit") != a["audit_id"] \
                or type(a.get("group_id")) is not str or att.get("group_id") != a["group_id"] \
                or type(a.get("decision_hash")) is not str:
            audit_ok = False
        # The stored decision must recompute to the hash the attempt settled on.
        try:
            recomputed = decision_hash(kind, key, a.get("group_id"), outcome, a.get("decided_by"),
                                       a.get("basis_kind"), a.get("evidence_ref"), uuids)
        except (TypeError, ValueError):
            recomputed = None
        if not recomputed or type(a.get("decision_hash")) is not str \
                or recomputed != a["decision_hash"] \
                or (att is not None and recomputed != att.get("dh")):
            checks.append({"decision_hash_holds": False})
            audit_ok = False
        proof_uuids = [p.get("uuid") for p in proof if type(p) is dict]
        if outcome == "contained":
            # Mixed-type proof uuids (int beside str) crashed sorted().
            if not uuids or any(type(u) is not str for u in proof_uuids) \
                    or sorted(proof_uuids) != sorted(uuids) or len(proof) != len(uuids):
                checks.append({"proof_covers_episode_uuids": False})
                audit_ok = False
        elif outcome == "no_write":
            if uuids or proof or type(a.get("basis_kind")) is not str \
                    or a["basis_kind"] not in NO_WRITE_BASES \
                    or type(a.get("evidence_ref")) is not str \
                    or len(a["evidence_ref"].strip()) < 8 \
                    or (att is not None and (att.get("recorded") or not att.get("proof_key"))):
                audit_ok = False
        for p in proof:
            if type(p) is not dict or _clean_id(p.get("uuid"), 200) is None \
                    or type(p.get("basis")) is not str \
                    or p["basis"] not in ("recorded_uuid", "content_fingerprint_after_attempt") \
                    or type(p.get("content_sha256")) is not str:
                checks.append({"link_proof_entry_corrupt": True})
                audit_ok = False
                continue
            nodes = await _rows(graphiti, "MATCH (e:Episodic {uuid:$u}) RETURN e.group_id AS g, "
                                          "coalesce(e.content,'') AS c", u=p["uuid"])
            ok = (len(nodes) == 1 and type(nodes[0]) is dict
                  and type(nodes[0].get("g")) is str and type(a.get("group_id")) is str
                  and nodes[0]["g"] == a["group_id"]
                  and type(nodes[0].get("c")) is str and len(nodes[0]["c"]) <= 1_000_000
                  and _sha(nodes[0]["c"]) == p["content_sha256"] and att is not None)
            if ok and p["basis"] == "recorded_uuid":
                ok = bool(att.get("recorded")) and att["recorded"] == p["uuid"]
            elif ok:
                # Re-derive the link from live content, not just the stored
                # hashes: a None/missing proof key proves nothing.
                proof_key = att.get("proof_key")
                text = nodes[0]["c"]
                ok = (type(proof_key) is str and bool(proof_key)
                      and p.get("attempt_proof_key") == proof_key
                      and (proof_key in {fingerprint(text), legacy_fingerprint(text)}
                           if kind == "ingest" else _sha(text) == proof_key))
            checks.append({"uuid": p["uuid"], "basis": p["basis"], "holds": bool(ok)})
            audit_ok = audit_ok and bool(ok)
        if outcome == "no_write" and att is not None:
            try:
                still_none = not await _candidates(graphiti, kind, key, att)
            except CandidateScanTooLarge:
                # Scan bound exceeded: absence of a candidate is not
                # proven, so the basis does not verify (no crash).
                checks.append({"candidate_scan_too_large": True})
                still_none = False
            checks.append({"no_provable_candidate_now": still_none})
            audit_ok = audit_ok and still_none
        verified = verified or audit_ok
        out["audits"].append(_audit_echo(a, uuids) | {"checks": checks})
    out["basis_verified"] = verified if audits else None
    return out
