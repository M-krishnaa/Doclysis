"""Rules-based router (Step 9, spec section 7.4). Rules only, first match wins.

    1. privacy says local-only (sensitive chunk, user toggle, pattern)  -> local
    2. no remote model configured                                       -> local
    (experiment switch force_remote: every other question               -> remote)
    3. comparison or multi-step wording in the question                 -> remote
    4. several documents strongly involved                              -> remote
    5. otherwise (a straightforward factual question)                   -> local

"Strongly involved": a document with at least one context chunk whose reranker
score reaches `doc_score`. Distractor chunks from unrelated contracts usually score
far lower, so counting every document in the context would send almost everything
remote. Large structured extraction (spec rule) belongs to Analyze (Step 11).

The router decides on the pack that will be sent; it never adds chunks. Every
decision carries a human-readable reason and the features it used.
"""

from dataclasses import dataclass, field

from docylsis.generation.context import ContextPack
from docylsis.retrieval.search import Hit
from docylsis.routing.privacy import PrivacyDecision
from docylsis.tracing import span

COMPARISON_WORDS = ("compare", "comparison", "difference", "differ", "versus", " vs ", "contrast",
                    "both", "each agreement", "each contract", "and which", "which of the", "between the")
MULTISTEP_WORDS = ("step by step", "first", "then", "after that", "calculate", "how many in total",
                   "sum of", "if so", "and if", "what happens if")


@dataclass(frozen=True)
class RouteDecision:
    route: str                       # "local" | "remote"
    reason: str                      # human-readable
    rule: str                        # privacy | no_remote | comparison | multi_step | multi_document | default
    features: dict = field(default_factory=dict)


def _matches(question: str, words: tuple[str, ...]) -> list[str]:
    q = " " + " ".join(question.lower().split()) + " "
    return [w.strip() for w in words if w in q]


def strong_documents(hits: list[Hit], pack: ContextPack, doc_score: float) -> list[str]:
    in_pack = set(pack.chunk_ids)
    return sorted({h.chunk.document_id for h in hits if h.chunk.chunk_id in in_pack and h.score >= doc_score})


def route(question: str, hits: list[Hit], pack: ContextPack, privacy: PrivacyDecision, *,
          remote_available: bool, doc_score: float, force_remote: bool = False) -> RouteDecision:
    comparison = _matches(question, COMPARISON_WORDS)
    multistep = _matches(question, MULTISTEP_WORDS)
    docs = strong_documents(hits, pack, doc_score)
    features = {"comparison_words": comparison, "multistep_words": multistep, "strong_documents": len(docs),
                "doc_score": doc_score, "context_chunks": len(pack.chunks), "remote_available": remote_available}
    with span("route", **{k: v for k, v in features.items()}) as attrs:
        if privacy.local_only:
            d = RouteDecision("local", "kept local for privacy: " + ", ".join(privacy.reasons), "privacy", features)
        elif not remote_available:
            d = RouteDecision("local", "no remote model is configured", "no_remote", features)
        elif force_remote:
            d = RouteDecision("remote", "experiment arm: every question goes to the strong model", "forced", features)
        elif comparison:
            d = RouteDecision("remote", f"comparison wording ({', '.join(comparison)})", "comparison", features)
        elif multistep:
            d = RouteDecision("remote", f"multi-step wording ({', '.join(multistep)})", "multi_step", features)
        elif len(docs) >= 2:
            d = RouteDecision("remote", f"{len(docs)} documents involved", "multi_document", features)
        else:
            d = RouteDecision("local", "straightforward question about one document", "default", features)
        attrs.update(route=d.route, rule=d.rule, reason=d.reason)
    return d


def route_analysis(privacy: PrivacyDecision, *, local_batches: int, remote_available: bool,
                   large_batches: int) -> RouteDecision:
    """Analyze mode (spec 7.4, 7.10): a sensitive document or a local-only request stays
    local; a large job (more local sections than `large_batches`) goes remote if allowed."""
    features = {"local_batches": local_batches, "large_batches": large_batches, "remote_available": remote_available}
    with span("route", mode="analyze", **features) as attrs:
        if privacy.local_only:
            d = RouteDecision("local", "kept local for privacy: " + ", ".join(privacy.reasons), "privacy", features)
        elif not remote_available:
            d = RouteDecision("local", "no remote model is configured", "no_remote", features)
        elif local_batches > large_batches:
            d = RouteDecision("remote", f"large job: {local_batches} sections at the local context size",
                              "large_extraction", features)
        else:
            d = RouteDecision("local", f"small job: {local_batches} sections", "default", features)
        attrs.update(route=d.route, rule=d.rule, reason=d.reason)
    return d
