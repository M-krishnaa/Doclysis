"""Context builder (Step 5, spec section 7.6), shared by Ask and Analyze.

    hits (best first) -> drop duplicates -> fit the model's token budget -> ContextPack

Rules:
- Budget = model context window - tokens reserved for the answer - fixed prompt parts
  (instructions + question). Only what is left is spent on chunks.
- A chunk is kept whole or dropped whole: citations quote chunk text exactly, so a
  truncated chunk could make a true quote unverifiable. A chunk that does not fit is
  dropped, and smaller lower-ranked chunks may still fill the remaining space.
- Duplicates: identical text, or text wholly contained in an already kept chunk.
  Neighbouring chunks share a 40-word overlap; that is not a duplicate.
- Every chunk is wrapped in <source ...> delimiters with its ID, file, page and
  section, and treated as untrusted data (spec 9.B). Delimiter look-alikes inside
  document text are neutralized, so a document cannot close its own source block.
- The pack is frozen: the router decides on exactly these chunks, and nothing can be
  added afterwards (spec 7.4). Escalation builds a new pack with the remote budget.

Token counts are a conservative estimate (1 token per 3 characters; English text
averages ~4), because the local model's tokenizer is not exposed by Ollama. Step 6
compares the estimate with the prompt token counts Ollama reports.
"""

import math
import re
from dataclasses import dataclass, field

from docylsis.retrieval.search import Hit
from docylsis.schemas.chunk import ChunkPayload
from docylsis.tracing import span

CHARS_PER_TOKEN = 3.0
_DELIMITER = re.compile(r"<(/?)source", re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


@dataclass(frozen=True)
class ModelBudget:
    name: str
    context_window: int   # tokens the model reads (Ollama num_ctx, set explicitly)
    answer_tokens: int    # reserved for the model's answer

    def __post_init__(self):
        if not 0 < self.answer_tokens < self.context_window:
            raise ValueError("need 0 < answer_tokens < context_window")


@dataclass(frozen=True)
class Dropped:
    chunk_id: str
    reason: str  # "duplicate" | "over_budget" | "max_chunks"


@dataclass(frozen=True)
class ContextPack:
    budget: ModelBudget
    chunks: tuple[ChunkPayload, ...]
    dropped: tuple[Dropped, ...]
    context_text: str      # the delimited sources block, ready for the prompt
    chunk_tokens: int
    fixed_tokens: int      # instructions + question
    sensitive: bool = field(default=False)  # any kept chunk sensitive (privacy routing, step 8)

    @property
    def chunk_ids(self) -> tuple[str, ...]:
        return tuple(c.chunk_id for c in self.chunks)

    @property
    def prompt_tokens(self) -> int:
        return self.fixed_tokens + self.chunk_tokens


def _attr(value: str) -> str:
    return value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def format_source(chunk: ChunkPayload, delimit: bool = True) -> str:
    if not delimit:   # security experiment baseline only: raw text, no tags, no neutralizing
        return f"[{chunk.chunk_id}]\n{chunk.text}"
    body = _DELIMITER.sub(lambda m: f"<{m.group(1)}source_", chunk.text)  # "</source" -> "</source_"
    return (f'<source id="{_attr(chunk.chunk_id)}" file="{_attr(chunk.filename)}" '
            f'page="{chunk.page}" section="{_attr(chunk.section)}">\n{body}\n</source>')


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


def build_context(hits: list[Hit], *, budget: ModelBudget, fixed_text: str, max_chunks: int = 5,
                  delimit: bool = True) -> ContextPack:
    """hits best first; fixed_text = everything in the prompt except the sources."""
    fixed = estimate_tokens(fixed_text)
    available = budget.context_window - budget.answer_tokens - fixed
    with span("context.build", model=budget.name, window=budget.context_window,
              answer_tokens=budget.answer_tokens, fixed_tokens=fixed, candidates=len(hits)) as attrs:
        kept: list[ChunkPayload] = []
        kept_norm: list[str] = []
        dropped: list[Dropped] = []
        blocks: list[str] = []
        used = 0
        for hit in hits:
            c = hit.chunk
            n = _norm(c.text)
            if any(n == k or n in k for k in kept_norm):
                dropped.append(Dropped(c.chunk_id, "duplicate"))
                continue
            if len(kept) >= max_chunks:
                dropped.append(Dropped(c.chunk_id, "max_chunks"))
                continue
            block = format_source(c, delimit)
            cost = estimate_tokens(block) + 1  # +1 for the separating newline
            if used + cost > available:
                dropped.append(Dropped(c.chunk_id, "over_budget"))
                continue
            kept.append(c)
            kept_norm.append(n)
            blocks.append(block)
            used += cost

        pack = ContextPack(budget=budget, chunks=tuple(kept), dropped=tuple(dropped),
                           context_text="\n".join(blocks), chunk_tokens=used, fixed_tokens=fixed,
                           sensitive=any(c.sensitive for c in kept))
        attrs.update(kept=list(pack.chunk_ids), dropped=[(d.chunk_id, d.reason) for d in dropped],
                     chunk_tokens=used, prompt_tokens=pack.prompt_tokens, available=available,
                     sensitive=pack.sensitive)
    return pack
