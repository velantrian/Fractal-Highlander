"""Central model policy for Fractal Memory.

Keep active runtime defaults in one place. Historical model references belong in
docs/AI_MODEL_EVOLUTION.md and must not silently become runtime defaults again.
"""

import unicodedata

from core.text_utils import (
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
)

MODEL_POLICY_AS_OF = "2026-08-24"

_MAX_CONTEXT_CHARS = 64
_MAX_MODEL_CHARS = 256
# Public alias: every surface that accepts/attests a model name
# (config, llm env selection, doctor, embeddings) must share this one
# bound, or a name one surface attests "ok" is silently discarded by
# another and a different model answers (probed 2026-12-17: llm env
# cap was 128, config 200, doctor/policy/embeddings 256).
MAX_MODEL_CHARS = _MAX_MODEL_CHARS

# Mc-class viramas (plus musical combining stems) render as nothing after
# a base letter, unlike visible Mc vowel signs: "summary"+U+A9C0 silently
# rerouted to the expensive chat model and "gpt-5"+U+A9C0 silently lost
# reasoning handling (same set as authorship/read_receipts).
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _plain(value, field: str, max_chars: int) -> str:
    """Exact plain str, raw-capped and padding-stripped, or raise.

    A str subclass can lie in strip()/lower()/rsplit()/__len__ and attest
    "summary" (cheap model) or a reasoning family over different stored
    characters, and a lying __len__ bypassed the cap so a 100k value was
    scanned whole. Only the exact type is trusted; padding (including
    tabs) is stripped before the interior checks, so honest padding is
    accepted while interior look-alikes below are refused.
    """
    if value is None:
        return ""
    if type(value) is not str:
        raise TypeError(f"{field} must be a string")
    if len(value) > max_chars:
        raise ValueError(f"{field} exceeds {max_chars} characters")
    # Only honest padding is stripped: ASCII whitespace and space
    # separators. Line/paragraph separators (Zl/Zp) and format chars are
    # look-alikes, not padding, and stay for _reject_dirty to refuse.
    return value.strip(" \t\r\n\f\v\u00a0\u1680\u2000\u2001\u2002\u2003"
                       "\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
                       "\u202f\u205f\u3000")


def _reject_dirty(value: str, field: str) -> None:
    # Bidi/zero-width/surrogate look-alikes ("summary\u200b",
    # "gpt-5\u202e") must not silently reroute to the expensive chat
    # model or lose reasoning-model handling. A Cyrillic homoglyph
    # ("summ\u0430ry") did exactly that reroute silently, and a
    # non-ASCII dash ("gpt\u20115.6") silently lost reasoning handling;
    # both are refused loudly instead of misrouted quietly. Interior
    # space look-alikes (NBSP in "summ\u00a0ary" / "gpt-5\u00a0terra")
    # and combining marks ("summary\u0301", which NFKC composes to
    # "summar\u00fd" and so hid from the mixed-script check) rerouted
    # the same silent way, as did precomposed accented twins.
    # Bracket/quote wraps and sentence punctuation are copy-paste
    # malformations, not model/context spellings: "[gpt-5]" / "'gpt-5'" /
    # "gpt-5," silently lost reasoning handling and "[summary]" /
    # "summary." silently rerouted to the expensive chat model. Refuse
    # loudly like the twins below (llm._clean_model_name turns this into
    # a safe env fallback). Honest "+" ("command-r+") and "~" provider
    # prefixes stay legal, as do the separator spellings.
    if any(ch in "[](){}<>'\"`,;!?*#$%&^=" for ch in value):
        raise ValueError(f"{field} must not contain wrap characters")
    if value.isascii():
        # Fast path: interior space/control is the only ASCII look-alike;
        # mixed-script and accented twins are non-ASCII by definition.
        if " " in value or not value.isprintable():
            raise ValueError(f"{field} must not contain control characters")
        return
    if has_non_ascii_decimal_digit(value):
        # "gpt-\u0665" is NFKC-stable yet parses/renders as gpt-5's
        # numeric twin and silently lost reasoning handling.
        raise ValueError(f"{field} must not contain control characters")
    if any(ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES for ch in value):
        # Pipe/backslash twins ("openai\u00a6gpt-5", "summary\u2758")
        # render as the honest "|"/"\" separator: the So glyphs dodged
        # the category checks below and silently lost reasoning
        # handling / rerouted to the expensive model (probed
        # 2026-12-16). ASCII "|"/"\" stay legal separators.
        raise ValueError(f"{field} must not contain control characters")
    for ch in value:
        category = unicodedata.category(ch)
        # Blank glyphs and unassigned/private-use codepoints are not in
        # the categories above: braille blank (So), Hangul fillers (Lo),
        # object replacement (So), private use (Co) and noncharacters
        # (Cn) all passed, so "summary\u2800" silently rerouted to the
        # expensive chat model and "gpt-5\ue000" silently lost
        # reasoning handling. Emoji (also So) stay legal.
        # Separator look-alikes are not Pd/Cf either: math operators
        # (Sm: minus U+2212, division/fraction slashes, dot/bullet
        # operators), modifier symbols (Sk), non-ASCII punctuation
        # (Po/Pc/Pi/Pf/Ps/Pe: middle dot, bullet, undertie, «»【】)
        # and modifier-letter colon/accent glyphs (Lm) all passed, so
        # "summary\u2212" rerouted and "gpt-5\u2212" /
        # "openai\u2215gpt-5" lost reasoning handling silently.
        # Real modifier letters (Hawaiian \u02bbokina) stay legal.
        if category in {"Cc", "Cf", "Cn", "Co", "Cs", "Zl", "Zp", "Zs",
                        "Mn", "Me"} \
                or (ord(ch) > 127 and category in {
                    "Sm", "Sk", "Sc", "Po", "Pc", "Pi", "Pf", "Ps", "Pe"}) \
                or ch in "\u115f\u1160\u2800\u303f\u3164\uffa0\ufffc" \
                or ch in "\U00013441\U00013442\U0001d159" \
                or ch in MODEL_SEPARATOR_BOX_LOOKALIKES \
                or ch in IDENTIFIER_SEPARATOR_LOOKALIKES \
                or ch in "\u25e6" \
                or ch in "\u02c6\u02c7\u02c8\u02c9\u02ca\u02cb\u02cc" \
                or ch in "\u02d0\u02d1\u02f8" \
                or ch in _MC_VIRAMAS \
                or (category == "Pd" and ch != "-"):
            raise ValueError(f"{field} must not contain control characters")
        if ord(ch) > 127:
            decomposed = unicodedata.normalize("NFKD", ch)
            if decomposed != ch and all(
                    ord(c) < 128 or unicodedata.category(c) in {"Mn", "Me"}
                    for c in decomposed):
                raise ValueError(
                    f"{field} must not contain accented look-alikes")
    if is_mixed_script_identifier(value):
        raise ValueError(f"{field} must not mix Cyrillic and Latin letters")

# Current OpenAI runtime defaults.
# Terra balances capability and cost for interactive + extraction workloads.
# Luna is the lower-cost model for summaries and Graphiti's smaller prompts.
DEFAULT_CHAT_MODEL = "gpt-5.6-terra"
DEFAULT_SUMMARY_MODEL = "gpt-5.6-luna"
DEFAULT_GRAPHITI_MODEL = "gpt-5.6-terra"
DEFAULT_GRAPHITI_SMALL_MODEL = "gpt-5.6-luna"
DEFAULT_OPENAI_REASONING_EFFORT = "none"

# Kept stable because this remains a current OpenAI embedding family and changing
# embedding dimensions/model identity would require an explicit reindex decision.
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def default_model_for_context(context: str | None) -> str:
    """Resolve the built-in model default for a local LLM workload."""
    plain = _plain(context, "context", _MAX_CONTEXT_CHARS)
    if plain:
        _reject_dirty(plain, "context")
        # A dangling separator ("summary-", "-summary", "summary/")
        # silently rerouted to the expensive chat model and minted a
        # parallel env-override name; interior separators in honest
        # workloads ("chat-1", "my-workload") stay legal.
        if plain[0] in "-_/:.@|\\+~" or plain[-1] in "-_/:.@|\\+~":
            raise ValueError("context must not start or end with a separator")
    normalized = plain.lower()
    if normalized in {"summary", "general"}:
        return DEFAULT_SUMMARY_MODEL
    return DEFAULT_CHAT_MODEL


# Family name must end at a boundary: "gpt-50"/"o10" are not the gpt-5/o1
# families, while a provider prefix ("openai/gpt-5.6-terra") still is.
_REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4")

# Non-Latin "o" homoglyphs (Greek, Cyrillic, Armenian, Coptic,
# Cherokee, small-capital, IPA): "ο3" contains no Latin letter, so the
# mixed-script check stayed silent and reasoning handling was lost
# quietly (probed 2026-12-17). A twin o-family name refuses loudly
# below; honest foreign names ("модель-1", "α3") stay legal.
_O_TWINS = ("\u03bf\u039f\u043e\u041e\u0585\u0555\u2c9f\u2c9e"
            "\u13be\uab8e\u1d0f\u0254\u0275")  # Ꮎ lowercases to ꭰ


def is_reasoning_model(model: str) -> bool:
    """Return whether optional sampling params should be omitted for the model."""
    plain = _plain(model, "model", _MAX_MODEL_CHARS)
    if plain:
        _reject_dirty(plain, "model")
    # Provider prefixes arrive as "openai/gpt-5..." and "openai:gpt-5...";
    # the colon form silently lost reasoning handling, while a colon
    # variant suffix ("gpt-5:free") must keep it. The same silent loss
    # hit the other honest ASCII spellings: "openai\\gpt-5",
    # "openai|gpt-5", "openai@gpt-5", "openai.gpt-5" (dot-provider
    # registries) and underscore forms "gpt_5" / "o3_mini" /
    # "gpt-5_terra" / "openai_gpt-5". Check every separator-delimited
    # segment, each segment with "_" read as "-", and every
    # underscore-delimited suffix likewise. A hyphen is not a provider
    # separator: "my-gpt-5" stays non-reasoning. An empty segment is
    # malformed wherever it sits: a trailing separator leaves an
    # empty model name, a leading one attested True over an empty
    # provider ("/gpt-5"), and an interior one did too
    # ("openai//gpt-5", "gpt-5..terra"). A dangling joiner was just
    # as inconsistent ("-gpt-5" silently False, "_gpt-5"/"gpt-5-"
    # True). Refuse all of them loudly; llm._clean_model_name turns
    # the ValueError into a safe env fallback.
    if plain and (plain[0] in "-_" or plain[-1] in "-_"):
        raise ValueError("model must not start or end with a joiner")
    # Honest "+" / "~" were legal characters but neither separator nor
    # boundary, so "gpt-5+terra" / "o3+mini" / "~gpt-5" silently lost
    # reasoning handling while "gpt-5:free" kept it (Страж 2026-12-16).
    # One leading provider affix ("~openai/...", "+gpt-5") and one
    # trailing affix ("command-r+", "gpt-5+") stay legal; interior
    # "+"/"~" separate segments like ":"; doubled affixes leave an empty
    # segment and refuse loudly below.
    core = plain[1:] if plain[:1] in ("+", "~") else plain
    if core[-1:] in ("+", "~"):
        core = core[:-1]
    lowered = core.lower()
    for separator in ":\\|@.+~":
        lowered = lowered.replace(separator, "/")
    segments = lowered.split("/")
    if plain and not all(segments):
        raise ValueError("model must not contain an empty segment")
    for segment in segments:
        candidates = [segment.replace("_", "-")]
        candidates.extend(
            part.replace("_", "-")
            for part in segment.split("_")[1:])
        # "openai_o3_mini": the reasoning name itself contains "_",
        # so also try each underscore suffix rejoined with "-".
        parts = segment.split("_")
        candidates.extend(
            "-".join(parts[index:]) for index in range(1, len(parts)))
        for candidate in candidates:
            if len(candidate) >= 2 and candidate[0] in _O_TWINS \
                    and candidate[1] in "134" \
                    and (len(candidate) == 2 or candidate[2] in "-_"
                         or ord(candidate[2]) > 127):
                raise ValueError(
                    "model must not use a look-alike reasoning family")
            for prefix in _REASONING_PREFIXES:
                if candidate == prefix or candidate.startswith(
                        (prefix + "-", prefix + ".")):
                    return True
    return False
