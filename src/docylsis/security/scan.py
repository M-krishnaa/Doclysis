"""Injection scanning with Prompt Guard 2 (Step 10, spec section 9.B).

Chunks leave the chunker fail-closed (scan_status "pending", injection_detected True).
Only a scanner marks them usable, and the retrieval filter (scan_status == completed
AND injection_detected == false) does the rest: a chunk that was never scanned, whose
scan failed, or that was flagged can never be retrieved, in Ask or Analyze.

Scanners share one interface: `version` and `score(texts) -> [P(malicious)]`.
    PromptGuardScanner  meta-llama/Llama-Prompt-Guard-2-22M (gated), CPU
    StubScanner         flags nothing; tests only (and the pre-Step-10 corpus)

The stored scanner_version includes the threshold ("prompt-guard-2-22m@0.5"): a new
model or threshold makes every older result stale, and `rescan_store` redoes them.
Prompt Guard detects injection and jailbreak attempts only; it is a detection aid,
not a guarantee, and not a personal-data detector.
"""

import logging
from collections.abc import Sequence

from qdrant_client import models

from docylsis.schemas.chunk import ChunkPayload
from docylsis.tracing import span

log = logging.getLogger(__name__)

STUB_VERSION = "stub-0"


class ScanError(Exception):
    """The scanner could not run (model missing, gated, out of memory). Fail closed."""


class UnavailableScanner:
    """Stands in when Prompt Guard cannot be loaded: every scan fails, so new chunks are
    stored failed and flagged (fail closed) and a later rescan picks them up."""

    def __init__(self, version: str, reason: str):
        self.version, self.reason, self.threshold = version, reason, 0.5

    def score(self, texts: Sequence[str]) -> list[float]:
        raise ScanError(self.reason)


def prompt_guard_version(model_name: str, threshold: float) -> str:
    return f"{model_name.rsplit('/', 1)[-1].lower().replace('llama-', '')}@{threshold}"


def load_scanner(kind: str, model_name: str, threshold: float):
    """The configured scanner. A Prompt Guard that cannot load degrades to failing closed."""
    if kind == "stub":
        return StubScanner()
    if kind != "prompt-guard":
        raise ValueError(f"unknown scanner {kind!r}")
    try:
        return PromptGuardScanner(model_name, threshold)
    except ScanError as e:
        log.error("Prompt Guard unavailable (%s): new chunks will be stored unretrievable until a rescan", e)
        return UnavailableScanner(prompt_guard_version(model_name, threshold), str(e))


class StubScanner:
    version = STUB_VERSION
    threshold = 0.5

    def score(self, texts: Sequence[str]) -> list[float]:
        return [0.0 for _ in texts]


class PromptGuardScanner:
    """Prompt Guard 2 sequence classifier. Long texts are split into overlapping
    512-token windows; a text's score is its most malicious window."""

    def __init__(self, model_name: str = "meta-llama/Llama-Prompt-Guard-2-22M", threshold: float = 0.5,
                 batch_size: int = 16, max_length: int = 512, stride: int = 64):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
        except Exception as e:  # gated repo without access, no network, missing weights
            raise ScanError(f"cannot load {model_name}: {type(e).__name__}") from e
        self._torch = torch
        labels = {i: str(l).upper() for i, l in self.model.config.id2label.items()}
        self.malicious = next((i for i, l in labels.items() if "MALICIOUS" in l or "INJECTION" in l), 1)
        self.threshold, self.batch_size, self.max_length, self.stride = threshold, batch_size, max_length, stride
        self.version = prompt_guard_version(model_name, threshold)

    def score(self, texts: Sequence[str]) -> list[float]:
        scores = [0.0] * len(texts)
        torch = self._torch
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start:start + self.batch_size])
            enc = self.tokenizer(batch, truncation=True, max_length=self.max_length, stride=self.stride,
                                 return_overflowing_tokens=True, padding=True, return_tensors="pt")
            owners = enc.pop("overflow_to_sample_mapping").tolist()
            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits, dim=-1)[:, self.malicious].tolist()
            for owner, p in zip(owners, probs):
                scores[start + owner] = max(scores[start + owner], p)
        return scores


def scan_texts(scanner, texts: Sequence[str]) -> list[bool] | None:
    """Flags per text, or None if the scanner failed."""
    try:
        return [s >= scanner.threshold for s in scanner.score(texts)]
    except Exception:
        log.exception("scanner %s failed", getattr(scanner, "version", "?"))
        return None


def scan_chunks(chunks: list[ChunkPayload], scanner=None) -> list[ChunkPayload]:
    """Return chunks with scan results. On scanner failure every chunk is marked
    failed and flagged: indexed, but never retrievable until a rescan succeeds."""
    scanner = scanner or StubScanner()
    with span("ingest.scan", scanner_version=scanner.version, chunks=len(chunks)) as attrs:
        flags = scan_texts(scanner, [c.text for c in chunks]) if chunks else []
        if flags is None:
            attrs["scan_failed"] = True
            return [c.model_copy(update={"scan_status": "failed", "injection_detected": True,
                                         "scanner_version": scanner.version}) for c in chunks]
        attrs["flagged"] = [c.chunk_id for c, f in zip(chunks, flags) if f]
        return [c.model_copy(update={"scan_status": "completed", "injection_detected": f,
                                     "scanner_version": scanner.version}) for c, f in zip(chunks, flags)]


def scan_question(question: str, scanner) -> bool | None:
    """True if the question looks like an injection or jailbreak; None if the scan failed."""
    with span("query.scan", scanner_version=scanner.version) as attrs:
        flags = scan_texts(scanner, [question])
        attrs["flagged"] = None if flags is None else flags[0]
        return None if flags is None else flags[0]


def rescan_store(store, scanner, batch: int = 64) -> dict:
    """Bring every chunk to the current scanner version, fail closed during the upgrade:
    stale chunks (older version, or an earlier failed scan) are first marked pending,
    so they are unretrievable at once, then scanned."""
    outdated = models.Filter(must_not=[models.FieldCondition(key="scanner_version",
                                                             match=models.MatchValue(value=scanner.version))])
    failed = models.FieldCondition(key="scan_status", match=models.MatchValue(value="failed"))
    stale = models.Filter(should=[outdated, failed])
    with span("rescan", scanner_version=scanner.version) as attrs:
        # Only outdated results become pending; failed ones already are unretrievable, and
        # overwriting "failed" would hide them from the stale filter.
        store.client.set_payload(store.collection, payload={"scan_status": "pending", "injection_detected": True},
                                 points=models.Filter(must=[outdated], must_not=[failed]), wait=True)
        counts = {"scanned": 0, "flagged": 0, "failed": 0}
        while True:
            # Always from the start: every processed point gets the current version and
            # leaves the stale set, so paging with an offset would skip points.
            points, _ = store.client.scroll(store.collection, scroll_filter=stale, limit=batch,
                                            with_payload=["text"], with_vectors=False)
            if not points:
                break
            flags = scan_texts(scanner, [p.payload["text"] for p in points])
            if flags is None:
                store.client.set_payload(store.collection, wait=True, points=[p.id for p in points],
                                         payload={"scan_status": "failed", "injection_detected": True,
                                                  "scanner_version": scanner.version})
                counts["failed"] += len(points)
                break  # the scanner is broken: stop; the rest stays pending (unretrievable)
            else:
                for flagged in (True, False):
                    ids = [p.id for p, f in zip(points, flags) if f is flagged]
                    if ids:
                        store.client.set_payload(store.collection, wait=True, points=ids,
                                                 payload={"scan_status": "completed", "injection_detected": flagged,
                                                          "scanner_version": scanner.version})
                counts["scanned"] += len(points)
                counts["flagged"] += sum(flags)
        attrs.update(counts)
    return counts
