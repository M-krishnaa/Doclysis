"""Application settings, read from environment variables (prefix DOCYLSIS_) or a .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCYLSIS_", env_file=".env", extra="ignore")

    db_url: str = "sqlite:///docylsis.db"
    log_level: str = "INFO"
    uploads_dir: Path = Path("uploads")
    cache_dir: Path = Path("cache")  # parse cache (Step 1e)
    max_upload_bytes: int = 20 * 1024 * 1024

    # Chunking (Step 1b). Words, not tokens: ~1.3 BGE tokens per English word, so
    # 300 words is ~400 tokens, under BGE-small's 512-token limit.
    chunk_max_words: int = 300
    chunk_overlap_words: int = 40
    embedding_model: str = "bge-small-en-v1.5"

    # Qdrant (Step 1c). ":memory:" runs an in-process store (tests, no Docker).
    # 127.0.0.1, not localhost: on Windows "localhost" tries IPv6 first and each new
    # connection waits ~2 s before falling back (measured: 2057 ms vs 12 ms per call).
    qdrant_url: str = "http://127.0.0.1:6333"
    # seconds per Qdrant request; the client default (5 s) failed under memory pressure
    # while a 9B model was loaded (Experiment 2)
    qdrant_timeout: int = 30
    qdrant_collection: str = "chunks"
    # BM25 needs the average document length; ~ the mean chunk length in words.
    bm25_avg_len: float = 180.0

    # Retrieval (Step 2). candidates: how deep each list goes before hybrid fusion.
    retrieval_k: int = 10
    retrieval_candidates: int = 50
    rrf_k: int = 60

    # Reranking (Step 3): the top rerank_depth hybrid candidates are rescored.
    # 20 from the dev sweep (note 018): same nDCG@10 as 30/50/100, ~1.3 s vs 2.0-4.4 s.
    rerank_model: str = "ms-marco-MiniLM-L-6-v2"
    rerank_depth: int = 20

    # Injection scanning (Step 10). "prompt-guard" in the app; "stub" only for tests and
    # trusted documents. Results below the threshold count as clean. query_scan may be
    # switched off only for the injection experiment's baseline arm (spec 9.B).
    scanner: str = "prompt-guard"
    prompt_guard_model: str = "meta-llama/Llama-Prompt-Guard-2-22M"
    scan_threshold: float = 0.5
    query_scan: bool = True

    # Output sanitization (Step 12, spec 7.9 C). Off only for the injection experiment's
    # baseline arm. Approved URLs match by prefix; none by default.
    output_sanitize: bool = True
    # Security experiment switches (Step 13c, spec 8). Never change these in the app:
    # delimit_sources wraps chunks in <source> tags with the untrusted-data rule;
    # verify_answers runs the citation verifier; system_canary adds a secret to the
    # system prompt so canary-extraction attacks can be measured.
    delimit_sources: bool = True
    verify_answers: bool = True
    system_canary: str | None = None
    approved_urls: list[str] = []

    # Evidence check (Step 4). Set by `uv run python -m eval.calibrate_evidence` on the
    # dev split (run evidence-20261207-172215-c303, note 019); valid only for
    # evidence_calibrated_for (reranker@depth).
    evidence_signal: str = "top3_mean"
    evidence_threshold: float = 0.776
    evidence_calibrated_for: str = "ms-marco-MiniLM-L-6-v2@20"

    # Context budgets (Step 5). local_num_ctx is passed to Ollama explicitly: its
    # default can silently truncate long prompts. Remote is capped for cost.
    context_max_chunks: int = 5

    # Local model (Step 6), served by Ollama. 127.0.0.1 for the same reason as Qdrant.
    local_model: str = "qwen2.5:3b"
    ollama_url: str = "http://127.0.0.1:11434"

    # Remote model (Step 9): Claude through the official SDK (note 024). The key is read
    # from DOCYLSIS_ANTHROPIC_API_KEY or ANTHROPIC_API_KEY (environment or .env). Without
    # a key the router keeps every request local. Prices: Claude Haiku 5.5, prompts up
    # to 100K tokens, USD per million tokens; output tokens include thinking.
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("DOCYLSIS_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"))
    remote_model: str = "claude-haiku-5-5"
    remote_effort: str = "low"
    remote_usd_per_mtok_in: float = 0.10
    remote_usd_per_mtok_out: float = 0.50
    # Strong tier without API credit (decision note 029): "ollama" serves remote_model
    # (e.g. qwen3.5:9b, thinking off) from the local Ollama in the router's remote slot.
    # Privacy rules treat it exactly like a remote model, so they stay testable.
    remote_backend: Literal["anthropic", "ollama"] = "anthropic"
    remote_deadline: float = 300.0   # ollama backend: whole-call limit (a 9B model runs partly on CPU)
    # Experiment switch (Experiment 2): send every question to the strong tier unless
    # privacy keeps it local. Never on outside experiments.
    force_remote: bool = False
    # Router (Step 9): a document counts as "involved" when one of its context chunks
    # has at least this reranker score. Tuned on dev (note 024).
    router_doc_score: float = 3.0
    # Analyze (Step 11): a job needing more local sections than this goes remote if allowed.
    analyze_large_batches: int = 4
    local_num_ctx: int = 4096
    local_answer_tokens: int = 768
    remote_context_tokens: int = 32000
    remote_answer_tokens: int = 4096   # thinking + answer (adaptive thinking is on)


@lru_cache
def get_settings() -> Settings:
    return Settings()
