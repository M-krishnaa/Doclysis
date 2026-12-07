"""Cross-encoder reranking (Step 3).

A bi-encoder (BGE) embeds the question and each chunk separately, so the two never
"see" each other; that is what makes it fast enough to search everything. A
cross-encoder reads question and chunk together in one transformer pass and outputs
one relevance score, so it can weigh which words answer which. Too slow for the
whole corpus, fine for the top N candidates of the first stage.

Scores are raw logits from a model trained on MS MARCO web search, not
probabilities. They rank well; whether a threshold on them means "the evidence is
sufficient" is calibrated on the dev set in step 4 (spec section 7.3).
"""

from functools import cached_property

MODELS = {"ms-marco-MiniLM-L-6-v2": "cross-encoder/ms-marco-MiniLM-L-6-v2"}
MAX_TOKENS = 512


class Reranker:
    def __init__(self, name: str = "ms-marco-MiniLM-L-6-v2", device: str = "cpu"):
        if name not in MODELS:
            raise ValueError(f"unknown reranker {name!r}; known: {sorted(MODELS)}")
        self.name, self.device = name, device

    @cached_property
    def model(self):
        from sentence_transformers import CrossEncoder  # slow import, load once

        return CrossEncoder(MODELS[self.name], device=self.device, max_length=MAX_TOKENS)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self.model.predict([(query, t) for t in texts], batch_size=32)]
