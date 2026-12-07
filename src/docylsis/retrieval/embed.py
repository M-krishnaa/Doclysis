"""Dense embeddings with BGE-small through sentence-transformers, on CPU (Step 1c).

BGE v1.5 is trained asymmetrically: queries carry an instruction prefix, passages
do not. Mixing this up silently lowers retrieval quality, so both cases live here
and nowhere else.
"""

from functools import cached_property

MODELS = {"bge-small-en-v1.5": "BAAI/bge-small-en-v1.5"}
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DIM = 384
MAX_TOKENS = 512


class Embedder:
    def __init__(self, name: str = "bge-small-en-v1.5", device: str = "cpu"):
        if name not in MODELS:
            raise ValueError(f"unknown embedding model {name!r}; known: {sorted(MODELS)}")
        self.name, self.device = name, device

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer  # slow import, load once

        model = SentenceTransformer(MODELS[self.name], device=self.device)
        model.max_seq_length = MAX_TOKENS
        return model

    def count_truncated(self, texts: list[str]) -> int:
        """How many texts are longer than the model reads (the rest is cut off)."""
        lengths = [len(ids) for ids in self.model.tokenizer(texts)["input_ids"]]
        return sum(n > MAX_TOKENS for n in lengths)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        # Normalized vectors: cosine similarity equals the dot product.
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(QUERY_PREFIX + text, normalize_embeddings=True).tolist()
