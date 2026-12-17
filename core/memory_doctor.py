"""Read-only health diagnostics for Fractal Memory.

Every probe is time-bounded: a diagnostic that hangs on a dead database
or provider is worse than one that reports the failure. Error details
carry the exception type only — driver/provider messages can embed
connection URIs with credentials and must not reach a status report.
"""

from __future__ import annotations

import asyncio
import math
import sys
import unicodedata
from typing import Any

from core.config import get_config
from core.driver_bounds import bounded_await
from core.memory_ops import MemoryOps
from core.model_policy import is_reasoning_model
from core.text_utils import (
    MC_VIRAMA_GLYPHS,
    safe_type_name,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
)


def _validate_timeout(value: Any, field: str) -> float:
    # Exact types only: a float subclass __float__ can report 2.0 while
    # storing 1e9/NaN, defeating the bound this validation exists for.
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be a number of seconds")
    seconds = float(value)
    if not math.isfinite(seconds) or not 0 < seconds <= 60:
        raise ValueError(f"{field} must be within (0, 60] seconds")
    return seconds


# Glyphs that render as blank space but are not whitespace: a model name
# or report line built from them is invisible yet passes strip() checks.
# Egyptian full/half blank (U+13441/U+13442, Lo) and musical null
# notehead (U+1D159, So) render as nothing too (probed 2026-12-16:
# "gpt-5"+blank attested as a clean model, blank alone as identity).
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159"
)


# Mc-class viramas render as nothing after a base letter (unlike visible
# Mc vowel signs): "gpt" + U+A9C0 minted an invisible twin model name
# past the blank-glyph check (same set as read_receipts/retrieval).
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_invisible(ch: str) -> bool:
    # Mn/Me included: variation selectors (U+FE0F, U+E0100), combining
    # grapheme joiner leftovers and enclosing marks render as nothing
    # (or only restyle the base glyph), so "gpt-4" + U+FE0F forged a
    # visually identical twin in the report and attested model_policy.
    return (
        ch in _BLANK_GLYPHS
        or ch in _MC_VIRAMAS
        or unicodedata.category(ch) in {
            "Cc", "Cf", "Co", "Cn", "Cs", "Mn", "Me", "Zl", "Zp",
        }
    )


def _has_visible_identity(value: str) -> bool:
    # A name of only blanks/combining marks/private-use glyphs has no
    # visible identity: "ok" with an invisible model is a forged report.
    # Letter/digit/other-symbol only: "$" (Sc) attested a phantom model
    # no reader can name, same rule as knowledge/retrieval.
    return any(
        ch not in _BLANK_GLYPHS
        and (
            unicodedata.category(ch)[0] in "LN"
            or unicodedata.category(ch) == "So"
        )
        for ch in str.__getitem__(value, slice(4096))
    )


def _is_clean_model_name(value: Any) -> bool:
    """A model/recall identifier a provider could actually be called by.

    Visible identity alone let twins attest "ok": "gpt-4" + variation
    selector, NFD "cafe\\u0301", fullwidth "ｇｐｔ", a Cyrillic homoglyph
    inside "gpt", or a space-padded name all render as (or near) the
    honest model yet name a different one. Require the exact string to
    be bounded, unpadded, NFKC-stable, single-script and free of
    invisible glyphs anywhere — never canonicalise silently.
    """
    if type(value) is not str:
        return False
    # Same bound as model_policy._MAX_MODEL_CHARS: a longer name is
    # refused/discarded by the runtime, so attesting it "ok" is false.
    if not 0 < str.__len__(value) <= 256:
        return False
    if str.strip(value) != value:
        return False
    # Wrap/sentence punctuation and interior space are copy-paste
    # malformations model_policy._reject_dirty refuses ("[gpt-5]",
    # "gpt 5", "gpt;rm"); the doctor must not attest them healthy.
    # Honest "+", "~", "/" and ":" provider spellings stay legal.
    if any(ch in "[](){}<>'\"`,;!?*#$%&^= " for ch in value):
        return False
    if any(_is_invisible(ch) for ch in value):
        return False
    # Box/block separator shapes ("gpt-5"+U+2500) attested a twin
    # model name clean; they are dash/pipe/bracket look-alikes,
    # never a provider spelling (central registry in text_utils).
    # Same for the dash/underscore/apostrophe separator twins and
    # every non-ASCII punctuation/symbol category model_policy
    # refuses (dot/bullet/slash/quote twins: "gpt"+U+00B7+"5",
    # "gpt"+U+2010+"5"): the doctor must not attest "ok" a name
    # the runtime rejects loudly (probed 2026-12-16, 20 twins).
    # Honest ASCII separators and letters/emoji stay legal.
    if any(ch in MODEL_SEPARATOR_BOX_LOOKALIKES
           or ch in IDENTIFIER_COLON_LOOKALIKES
           or ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
           or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
           or ch in "\u25e6\u02c6\u02c7\u02c8\u02c9\u02ca\u02cb\u02cc"
                    "\u02d0\u02d1\u02f8"
           or (ord(ch) > 127 and unicodedata.category(ch) in {
               "Pd", "Po", "Pc", "Pi", "Pf", "Ps", "Pe",
               "Sm", "Sk", "Sc"})
           for ch in value):
        return False
    # Non-ASCII decimal digits are NFKC-stable numeric twins
    # ("gpt-٥" renders/parses as gpt-5): model_policy refuses them
    # loudly, so attesting them "ok" hides a silent env fallback
    # to a different model (probed 2026-12-16).
    if has_non_ascii_decimal_digit(value):
        return False
    # Precomposed accented letters ("café-5", "gpt-ü") are NFKC-stable,
    # so the NFKC check below missed them, while model_policy refuses
    # every non-ASCII char whose NFKD decomposition is ASCII plus
    # combining marks — the env name then silently falls back to a
    # different model under an "ok" attestation (probed 2026-12-17:
    # 488 such Lu/Ll chars). Mirror that rule exactly; letters with
    # no ASCII decomposition (ø, ß, æ, œ, ł) stay legal both sides.
    # Same for space separators: U+1680 OGHAM SPACE MARK is the one
    # Zs glyph NFKC leaves alone, and model_policy refuses all Zs.
    for ch in value:
        if unicodedata.category(ch) == "Zs":
            return False
        if ord(ch) > 127:
            decomposed = unicodedata.normalize("NFKD", ch)
            if decomposed != ch and all(
                    ord(c) < 128 or unicodedata.category(c) in {"Mn", "Me"}
                    for c in decomposed):
                return False
    # Dangling joiner/separator or an empty segment ("-gpt-5",
    # "gpt-5/", "openai//gpt-5", "gpt-5..terra") is refused by
    # model_policy.is_reasoning_model the same way; honest "~"
    # prefixes and "+" suffixes ("command-r+") stay legal, as do
    # interior "--"/"__" spellings the runtime accepts.
    if value[0] in "-_/\\|@.:" or value[-1] in "-_/\\|@.:":
        return False
    if any(a in "/\\|@:." and b in "/\\|@:."
           for a, b in zip(value, value[1:])):
        return False
    # Affix twins of the same empty segment: model_policy strips one
    # leading/trailing "+"/"~" provider affix, then reads interior
    # "+"/"~" as segment separators, so "++gpt-5", "gpt-5+~",
    # "gpt++terra", "+/gpt-5" and "gpt+/terra" all refuse there and
    # the env name silently falls back to a different model — the
    # doctor attested every one "ok" (probed 2026-12-16, 37 forms).
    # Mirror that segment logic exactly: after the one-affix strip,
    # no separator may lead, trail or sit beside another separator.
    # Honest "+gpt-5", "command-r+", "gpt+terra" and joiner-adjacent
    # "gpt-+terra" stay legal, as they are in the runtime.
    core = value[1:] if value[:1] in ("+", "~") else value
    if core[-1:] in ("+", "~"):
        core = core[:-1]
    if not core or core[0] in "/\\|@:.+~" or core[-1] in "/\\|@:.+~":
        return False
    if any(a in "/\\|@:.+~" and b in "/\\|@:.+~"
           for a, b in zip(core, core[1:])):
        return False
    if unicodedata.normalize("NFKC", value) != value:
        return False
    if is_mixed_script_identifier(value):
        return False
    if not _has_visible_identity(value):
        return False
    # Authoritative runtime gate, not another copied twin set: the
    # manual mirrors above drifted when model_policy learned the
    # small-capital/IPA twins ("ɢᴘᴛ-5" attested "ok" here while
    # _reject_dirty refused it and the env name silently fell back
    # to a different model, probed 2026-12-17: 104/3026 differential
    # fuzz cases doctor-only) and the o/digit family twins
    # ("ο3", "gpt-ƽ") only is_reasoning_model refuses. Ask the
    # runtime itself, exactly as llm._clean_model_name does; the
    # stricter doctor checks above (padding, colon twins) stay.
    try:
        is_reasoning_model(value)
    except (TypeError, ValueError):
        return False
    return True


def _safe_text(value: Any, *, cap: int = 200) -> str:
    """One bounded inert line for a status report: config/model strings
    are operator- or mutation-supplied and must not forge report lines."""
    # Exact str only: a subclass __getitem__ can hand back "clean" for
    # stored forged text, laundering it into the report.
    if type(value) is not str:
        return _safe_text(safe_type_name(value), cap=cap)
    # Slice before cleaning: scanning a mutated multi-megabyte string
    # to keep 200 chars is pure DoS. NFKC-fold the bounded head first
    # so honest NFD text ("cafe\u0301") survives as "café" while
    # fullwidth/compatibility twins fold to the name they imitate;
    # whatever combining/variation/virama marks remain after folding
    # are invisible twins and become "?". Folding can expand (ﬀ→ff),
    # so cap again after it.
    head = unicodedata.normalize(
        "NFKC", str.__getitem__(value, slice(cap)))
    return "".join(
        ch if not _is_invisible(ch) else "?"
        for ch in head[:cap])


# A total past any plausible graph size is a broken probe, not a fact:
# attesting 10**30 episodes as "ok" forges a healthy report.
_MAX_PLAUSIBLE_TOTAL = 10**12


def _safe_count(value: Any) -> int | None:
    # Exact int: a subclass with lying __le__ attested 10**30 episodes.
    if type(value) is not int:
        return None
    if not 0 <= value <= _MAX_PLAUSIBLE_TOTAL:
        return None
    return value


def _error_details(exc: BaseException) -> list[str]:
    # Real-type classification: isinstance consults __class__, so a
    # hostile exception whose __class__ property raises leaked its
    # secret verbatim past this sanitiser, and a __class__=TimeoutError
    # spoof forged the timeout line (probed 2026-12-17, HOLES=8/8
    # with the deep check below). Honest TimeoutError subclasses
    # still classify by their real type.
    if issubclass(type(exc), (asyncio.TimeoutError, TimeoutError)):
        return ["TimeoutError: probe exceeded its time budget"]
    # A forged exception class __name__ must not forge report lines.
    return [_safe_text(safe_type_name(exc))]


async def collect_memory_status(
    graphiti,
    *,
    deep: bool = False,
    timeout_seconds: float = 2.0,
    deep_timeout_seconds: float = 10.0,
) -> dict[str, Any]:
    """Collect bounded diagnostics without changing graph state.

    `deep=True` adds one semantic retrieval probe and can therefore invoke
    the configured embedding/provider path. Neither mode repairs or mutates
    state, and neither probe may run past its time budget.
    """
    # deep="false"/1 must never silently start the provider-backed probe:
    # only a real bool selects the mode (CY, 2026-12-15). Exact type,
    # not isinstance: a hostile __class__ property raised its secret
    # verbatim here and a __class__=bool spoof started deep mode
    # (probed 2026-12-17); bool has no subclasses to preserve.
    if type(deep) is not bool:
        raise ValueError("deep must be a bool")
    timeout_seconds = _validate_timeout(timeout_seconds, "timeout_seconds")
    deep_timeout_seconds = _validate_timeout(
        deep_timeout_seconds, "deep_timeout_seconds"
    )
    checks: list[dict[str, Any]] = []

    config = None
    try:
        config = get_config()
        config_errors = config.validate()
        # Exact list/tuple only: a subclass can hide stored errors behind
        # lying __bool__/__iter__/__getitem__ and attest "ok".
        if type(config_errors) in (list, tuple):
            bounded = (
                list.__getitem__(config_errors, slice(20))
                if type(config_errors) is list
                else tuple.__getitem__(config_errors, slice(20))
            )
            checks.append(
                {
                    "name": "configuration",
                    "status": "ok" if len(config_errors) == 0 else "error",
                    "details": [_safe_text(e) for e in bounded],
                }
            )
        else:
            checks.append(
                {
                    "name": "configuration",
                    "status": "error",
                    "details": [_safe_text(config_errors)],
                }
            )
    except BaseException as exc:  # noqa: BLE001 - report, do not crash
        # Sync surface: a mutated config validate() raising
        # KeyboardInterrupt/SystemExit escaped verbatim with its
        # secret-bearing message, bypassing the report entirely
        # (probed 2026-12-17). No await point here, so no genuine
        # outer cancellation can be swallowed; type name only.
        checks.append(
            {
                "name": "configuration",
                "status": "error",
                "details": _error_details(exc),
            }
        )

    try:
        # Sync acquisition first, apart from the await: a driver
        # attribute / execute_query raising KeyboardInterrupt before
        # returning a coroutine escaped verbatim with its message
        # (probed 2026-12-17); bounded_await only converts what the
        # coroutine itself raises. No await point yet, so converting
        # BaseException here cannot swallow outer cancellation.
        try:
            probe = graphiti.driver.execute_query("RETURN 1 AS ok")
        except BaseException as exc:  # noqa: BLE001
            raise RuntimeError(
                f"driver call raised {safe_type_name(exc)}") from None
        # bounded_await, not wait_for: a cancellation-swallowing driver
        # hung the doctor forever / forged an "ok" after the budget
        # (probed 2026-12-16); the abandoned probe is read-only.
        result = await bounded_await(probe, timeout_seconds)
        # Sync read of an untrusted result: a records property raising
        # SystemExit escaped the same way (probed 2026-12-17).
        try:
            records = getattr(result, "records", None)
        except BaseException as exc:  # noqa: BLE001
            raise RuntimeError(
                f"driver result raised {safe_type_name(exc)}") from None
        # Exact containers/dict only: subclass __getitem__/get forged
        # ok=1 over a stored ok=0. A non-dict row must be a real driver
        # Record by exact type identity (authorship/retrieval mirror):
        # any duck-typed object with get() -> 1, including a forged
        # class claiming __module__ = "neo4j._data", attested "ok"
        # over no storage at all (probed 2026-12-17), and its get()
        # could raise BaseException past the report. Read the real
        # Record through its own data() dict, base-class dict.get.
        first = None
        if type(records) in (list, tuple) and len(records) > 0:
            first = (
                list.__getitem__(records, 0)
                if type(records) is list
                else tuple.__getitem__(records, 0)
            )
        if type(first) is dict:
            ok_value = dict.get(first, "ok")
        else:
            module = sys.modules.get("neo4j._data")
            record_type = getattr(module, "Record", None) if module else None
            if record_type is not None and type(first) is record_type:
                try:
                    data = first.data()
                except BaseException:  # noqa: BLE001
                    data = None
                ok_value = dict.get(data, "ok") if type(data) is dict else None
            else:
                ok_value = None
        # True == 1 in Python: a boolean must not fake a healthy probe.
        neo4j_ok = type(ok_value) is int and ok_value == 1
        checks.append({"name": "neo4j", "status": "ok" if neo4j_ok else "error"})
    except asyncio.CancelledError:
        # bounded_await already turns a self-cancelling driver into
        # RuntimeError, so a CancelledError here is genuine outer
        # cancellation: never swallow it into an "error" check.
        raise
    except Exception as exc:  # noqa: BLE001
        checks.append(
            {"name": "neo4j", "status": "error", "details": _error_details(exc)}
        )

    if config is None:
        checks.append(
            {
                "name": "model_policy",
                "status": "error",
                "details": ["configuration unavailable"],
            }
        )
    else:
        try:
            raw_models = {
                "chat_model": config.llm.openai_model,
                "graphiti_model": config.llm.graphiti_openai_model,
                "graphiti_small_model": config.llm.graphiti_openai_small_model,
                "embedding_model": config.llm.embedding_model,
                "recall_mode": config.memory.recall_mode,
            }
            # An empty/garbage model name is a broken policy, not a
            # healthy one: mutated config must not attest "ok" with no
            # model at all — nor with an invisible/homoglyph twin of
            # one (see _is_clean_model_name).
            # recall_mode is not a model name: config only ever stores
            # the exact Literal off/auto/always, so a mutated "banana"
            # or non-canonical "AUTO" is broken policy, not healthy.
            models_ok = all(
                _is_clean_model_name(v)
                for k, v in raw_models.items() if k != "recall_mode"
            ) and type(raw_models["recall_mode"]) is str \
                and raw_models["recall_mode"] in ("off", "auto", "always")
            checks.append(
                {
                    "name": "model_policy",
                    "status": "ok" if models_ok else "error",
                    "details": {k: _safe_text(v) for k, v in raw_models.items()},
                }
            )
        except BaseException as exc:  # noqa: BLE001 - sync surface, as above
            checks.append(
                {
                    "name": "model_policy",
                    "status": "error",
                    "details": _error_details(exc),
                }
            )

    if deep:
        try:
            # Sync acquisition / totals read apart from the await, same
            # BaseException mirror as the neo4j probe (2026-12-17).
            try:
                memory = MemoryOps(graphiti, "diagnostic-read-only")
                probe = memory.search_memory(
                    "Fractal Memory diagnostic probe",
                    scopes=["knowledge"],
                    limit=1,
                    timeout_seconds=deep_timeout_seconds,
                )
            except BaseException as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"search call raised {safe_type_name(exc)}") from None
            result = await bounded_await(
                probe,
                # Outer bound covers provider work outside the graph budget.
                deep_timeout_seconds + 1.0,
            )
            try:
                totals = {
                    "episodes": _safe_count(
                        getattr(result, "total_episodes", None)),
                    "entities": _safe_count(
                        getattr(result, "total_entities", None)),
                    "edges": _safe_count(
                        getattr(result, "total_edges", None)),
                    "communities": _safe_count(
                        getattr(result, "total_communities", None)),
                }
            except BaseException as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"search result raised {safe_type_name(exc)}") from None
            checks.append(
                {
                    "name": "semantic_retrieval",
                    # Garbage totals are a failed probe, not a healthy one
                    # carrying NaN/bool/huge noise into the report.
                    "status": "ok" if all(v is not None for v in totals.values())
                    else "error",
                    "details": totals,
                }
            )
        except asyncio.CancelledError:
            raise  # genuine outer cancellation, as in the neo4j probe
        except Exception as exc:  # noqa: BLE001
            checks.append(
                {
                    "name": "semantic_retrieval",
                    "status": "error",
                    "details": _error_details(exc),
                }
            )
    else:
        checks.append(
            {
                "name": "semantic_retrieval",
                "status": "unprobed",
                "details": ["run memory-status --deep to probe provider-backed retrieval"],
            }
        )

    has_error = any(check["status"] == "error" for check in checks)
    return {
        "status": "error" if has_error else "ok",
        "mode": "deep" if deep else "fast",
        "checks": checks,
        "writes_performed": False,
    }
