"""Reciprocal Rank Fusion (Cormack et al., 2009), written out (Step 2).

    score(d) = sum over rankings r that contain d:  1 / (k + rank_r(d))     rank from 1

Only ranks are used, never raw scores: cosine similarities (0..1) and BM25 scores
(0..~30) live on different scales and cannot be added. k = 60 damps the head of each
list, so a document ranked well by both lists beats one ranked first by only one.
An RRF score is a ranking signal, not a confidence (spec section 7.3).
"""

from collections.abc import Sequence


def rrf(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked ID lists. Returns (id, score) best first; ties broken by ID so the
    order is deterministic."""
    if k < 1:
        raise ValueError("k must be >= 1")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
