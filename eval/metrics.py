"""Retrieval metrics for Experiment 1, written out (spec section 2: write the core yourself).

Relevance is judged per gold EVIDENCE item, not per chunk, because gold labels are
text spans (they survive chunking changes; chunk IDs would not):

    A chunk covers evidence e when it comes from e's document and contains a
    contiguous run of at least half of e's span words (tokens as in BM25).

Half, not all: a span cut by a chunk boundary is still found. Contiguous, not any
words: otherwise common words ("the party shall") would match nearly every chunk of
the same contract.

For one question with E evidence items and a ranked list of chunks:
    Recall@K = evidence items covered by the top K / E
    MRR      = 1 / rank of the first chunk covering any evidence (0 if none in the list)
    nDCG@K   = DCG / ideal DCG, binary gains. A chunk gains 1 only if it covers an
               evidence item no higher-ranked chunk covered yet, so ten overlapping
               chunks of the same clause count once. Ideal: min(E, K) gains at ranks 1..
"""

import math
import random
from collections.abc import Sequence

from docylsis.retrieval.sparse import tokenize


def longest_common_run(a: Sequence[str], b: Sequence[str]) -> int:
    """Length of the longest contiguous word sequence found in both (dynamic programming)."""
    best, prev = 0, [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def covers(chunk_text: str, span: str, min_fraction: float = 0.5) -> bool:
    span_words = tokenize(span)
    if not span_words:
        return False
    return longest_common_run(span_words, tokenize(chunk_text)) >= math.ceil(min_fraction * len(span_words))


# Below, ranked[i] is the set of evidence indices that the chunk at rank i+1 covers.

def recall_at_k(ranked: list[set[int]], n_evidence: int, k: int) -> float:
    if n_evidence == 0:
        raise ValueError("recall is undefined without evidence")
    found = set().union(*ranked[:k]) if ranked[:k] else set()
    return len(found) / n_evidence


def mrr(ranked: list[set[int]]) -> float:
    for rank, ev in enumerate(ranked, 1):
        if ev:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list[set[int]], n_evidence: int, k: int = 10) -> float:
    if n_evidence == 0:
        raise ValueError("nDCG is undefined without evidence")
    seen: set[int] = set()
    dcg = 0.0
    for rank, ev in enumerate(ranked[:k], 1):
        new = ev - seen
        if new:
            dcg += 1.0 / math.log2(rank + 1)
            seen |= new
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(n_evidence, k) + 1))
    return dcg / ideal


def bootstrap_ci(values: Sequence[float], n: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile bootstrap interval over questions. Two arms whose intervals
    overlap are not shown to differ (spec section 8)."""
    if not values:
        raise ValueError("no values")
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    lo, hi = means[int(alpha / 2 * n)], means[int((1 - alpha / 2) * n) - 1]
    return sum(values) / len(values), lo, hi


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n: int = 2000, alpha: float = 0.05,
                          seed: int = 0) -> tuple[float, float, float]:
    """Mean of (a - b) per question with its interval. Arms run on the same questions, so
    the paired difference is the right test: if the interval contains 0, no win."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty lists")
    return bootstrap_ci([x - y for x, y in zip(a, b)], n=n, alpha=alpha, seed=seed)
