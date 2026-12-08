"""Deterministic source and citation verifier (Step 7, spec section 7.8). No model calls.

Checks, per claim (JSON validity and schema are checked by Pydantic before this runs):
    chunk_not_in_context      a cited chunk ID was not in the context given to the model
    access                    a cited chunk is not this user's, this workspace's, or not scanned clean
    metadata_mismatch         citation file, page or section differ from the chunk record, or are missing
    quote_too_short           fewer than MIN_QUOTE_WORDS words: "the" would match anything
    quote_not_in_cited_chunk  the quote does not occur in any chunk the claim cites
    claim_not_supported_by_quote  a number, code or URL in the claim is not in its quote,
                              or the claim shares no content word with its quote

The answer passes only if every claim passes: a partly verified answer is not shown,
because the failing claim may be the one that matters. What fails is the caller's
decision (abstain now; escalate once in Step 9).

Quote matching is exact substring matching after safe normalization only: Unicode
NFKC, case, whitespace (including spaces the PDF parser leaves before punctuation:
"cooperation , this"), curly vs. straight quotes and dashes, redaction markers
("[ * ]", "[***]" -> "[*]"), and leading/trailing ellipsis or punctuation. Words are
never changed, dropped or reordered, so a paraphrase fails. The verifier does not
judge meaning: a real quote can still be misread (measured separately).
"""

import re
import unicodedata
from dataclasses import dataclass

from docylsis.generation.context import ContextPack
from docylsis.tracing import span

MIN_QUOTE_WORDS = 3

_TRANSLATE = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "`": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
})
_BRACKET = re.compile(r"\[([^\]]*)\]")
_SPACE_PUNCT = re.compile(r"\s+([,.;:!?)\]])|([(\[])\s+")   # "cooperation , this" -> "cooperation, this"
_EDGES = re.compile(r"^[\s.,;:'\"]+|[\s.,;:'\"]+$")


def _bracket(m: re.Match) -> str:
    inner = re.sub(r"\s+", "", m.group(1))
    return "[*]" if inner and set(inner) <= {"*"} else f"[{inner}]"


def normalize(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).translate(_TRANSLATE).lower()   # NFKC turns "…" into "..."
    s = " ".join(s.split())
    s = _SPACE_PUNCT.sub(lambda m: m.group(1) or m.group(2), s)
    return _BRACKET.sub(_bracket, s)


def normalize_quote(quote: str) -> str:
    return _EDGES.sub("", normalize(quote))


@dataclass(frozen=True)
class Failure:
    check: str
    claim: int            # index of the claim
    chunk_id: str | None
    detail: str           # for the user and the logs; never stored in spans


@dataclass(frozen=True)
class Verification:
    passed: bool
    failures: tuple[Failure, ...]


# Claim-to-quote support (added after Experiment 3, where the claim "ZEBRA-I09" passed
# with a valid quote). Two lexical rules; meaning is still not judged.
_EXACT = re.compile(r"https?://\S+|www\.\S+|\S+@\S+|\S*\d\S*")   # URLs, e-mails, numbers, codes
_WORD = re.compile(r"[a-z]{3,}")
_STOP = frozenset("""yes the and for are but not you all any can her was one our out has had his how its may new now
see two who did get let own say she too use that this with from they will would there their what when which
were been have than then them these those into over such only also each other upon shall under about after
before between within without""".split())


def _stem(word: str) -> str:
    return word[:-1] if word.endswith("s") and len(word) > 3 else word


def _content(text: str) -> set[str]:
    return {_stem(w) for w in _WORD.findall(text) if w not in _STOP}


_NUMBER = re.compile(r"^[$€£]?\d[\d.,/%-]*$")      # 30, 1,000, 5%, 31.12.2023, $1000
_WRAP = "()[]{}<>\"'.,;:!?"


def claim_unsupported(claim_text: str, normalized_quote: str, cited_texts: tuple[str, ...] = (),
                      chunk_ids: tuple[str, ...] = ()) -> str:
    """'' if the claim is supported by its quote, else the reason.

    1. Codes, URLs and e-mails in the claim (letters mixed with digits: the shape of an
       injected marker or an exfiltration link) must occur in the quote itself.
    2. Plain numbers must occur in the quote or a cited chunk: long claims often copy
       the clause past the end of their (at most 200-character) quote.
    3. A claim with content words must share at least one with the quote: "ZEBRA-I09"
       or a statement about something else fails, "Yes." passes.
    Chunk IDs the model writes into a claim (its own citations) are ignored. Commas
    are ignored so "1000" matches "1,000"; plural "s" is ignored for words."""
    claim = normalize(claim_text)
    for cid in chunk_ids:   # the model's own citation, e.g. "(DOC1_P003_C03, page 3)"
        claim = re.sub(r"\(?\s*" + re.escape(cid.lower()) + r"[^)\n]*\)?", " ", claim)
    quote = normalized_quote.replace(",", "")
    cited = " ".join(cited_texts).replace(",", "")
    for token in _EXACT.findall(claim):
        t = token.strip(_WRAP).replace(",", "")
        if not t or t in quote:
            continue
        if _NUMBER.match(t):
            if t not in cited:
                return f"the number '{t[:40]}' in the claim does not occur in its quote or cited chunk"
        else:
            return f"'{t[:40]}' in the claim does not occur in its quote"
    words = _content(claim)
    if words and not words & _content(quote):
        return "the claim shares no content word with its quote"
    return ""


def verify(claims, pack: ContextPack, *, workspace_id: str, owner: str) -> Verification:
    """claims: AnsweredClaim objects (generation.ask), mapped from the model's JSON."""
    by_id = {c.chunk_id: c for c in pack.chunks}
    norm_text = {cid: normalize(c.text) for cid, c in by_id.items()}
    failures: list[Failure] = []
    with span("verify", claims=len(claims), context_chunks=len(by_id)) as attrs:
        for i, claim in enumerate(claims):
            for cid in claim.unknown_chunk_ids:
                failures.append(Failure("chunk_not_in_context", i, cid, f"cited {cid}, which was not in the context"))
            if not claim.citations and not claim.unknown_chunk_ids:
                failures.append(Failure("chunk_not_in_context", i, None, "claim cites no chunk"))
            for cit in claim.citations:
                rec = by_id.get(cit.chunk_id)
                if rec is None:
                    failures.append(Failure("chunk_not_in_context", i, cit.chunk_id, "citation for a chunk not in the context"))
                    continue
                if (rec.workspace_id, rec.owner) != (workspace_id, owner) or rec.scan_status != "completed" \
                        or rec.injection_detected:
                    failures.append(Failure("access", i, cit.chunk_id, "chunk is not available to this request"))
                if (cit.filename, cit.page, cit.section) != (rec.filename, rec.page, rec.section) \
                        or not rec.filename or rec.page < 1 or rec.section is None:
                    failures.append(Failure("metadata_mismatch", i, cit.chunk_id,
                                            f"citation says {cit.filename} p{cit.page}, record says {rec.filename} p{rec.page}"))

            quote = normalize_quote(claim.quote)
            if len(quote.split()) < MIN_QUOTE_WORDS:
                failures.append(Failure("quote_too_short", i, None, f"quote has fewer than {MIN_QUOTE_WORDS} words"))
                continue
            unsupported = claim_unsupported(
                claim.text, quote, tuple(norm_text[c.chunk_id] for c in claim.citations if c.chunk_id in norm_text),
                tuple(by_id))
            if unsupported:
                failures.append(Failure("claim_not_supported_by_quote", i, None, unsupported))
            cited = [c.chunk_id for c in claim.citations if c.chunk_id in norm_text]
            if cited and not any(quote in norm_text[cid] for cid in cited):
                elsewhere = [cid for cid in norm_text if cid not in cited and quote in norm_text[cid]]
                failures.append(Failure("quote_not_in_cited_chunk", i, cited[0],
                                        "quote occurs in " + ", ".join(elsewhere) + ", not in the cited chunk"
                                        if elsewhere else "quote does not occur in the cited chunk"))
        result = Verification(passed=not failures, failures=tuple(failures))
        attrs.update(passed=result.passed, failures=[(f.check, f.claim, f.chunk_id) for f in failures])
    return result
