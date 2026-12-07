"""BM25 as sparse vectors, split between this module and Qdrant (Step 1c).

BM25 score of a document d for a query q:

    sum over terms t in q:  IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

The right-hand factor depends only on the document, so it is computed here once at
indexing time and stored as the sparse vector's value for term t. IDF depends on the
whole collection, which changes with every upload, so Qdrant computes it at query
time (sparse vector `modifier=IDF`). The query vector is 1.0 for each distinct query
term; Qdrant's dot product then adds up IDF(t) * stored value = the BM25 score.

Terms become vector indices by hashing. Python's hash() is salted per process, so a
fixed hash (BLAKE2b, 4 bytes) keeps indices stable between indexing and querying.
"""

import hashlib
import re
from collections import Counter

K1 = 1.2   # term-frequency saturation: the 5th "terminate" adds much less than the 1st
B = 0.75   # length normalization: long chunks do not win just by containing more words

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric runs. No stemming or stop words: IDF already makes
    common words cheap, and exact legal terms ("indemnify") should match exactly."""
    return _TOKEN.findall(text.lower())


def term_index(term: str) -> int:
    return int.from_bytes(hashlib.blake2b(term.encode("utf-8"), digest_size=4).digest(), "big")


def _to_sparse(weights: dict[str, float]) -> tuple[list[int], list[float]]:
    merged: dict[int, float] = {}
    for term, w in weights.items():  # a hash collision merges two terms (rare, 2^32 space)
        idx = term_index(term)
        merged[idx] = merged.get(idx, 0.0) + w
    indices = sorted(merged)
    return indices, [merged[i] for i in indices]


def bm25_document(text: str, avg_len: float, k1: float = K1, b: float = B) -> tuple[list[int], list[float]]:
    tokens = tokenize(text)
    norm = k1 * (1 - b + b * len(tokens) / avg_len)
    return _to_sparse({t: tf * (k1 + 1) / (tf + norm) for t, tf in Counter(tokens).items()})


def bm25_query(text: str) -> tuple[list[int], list[float]]:
    return _to_sparse({t: 1.0 for t in set(tokenize(text))})
