"""Evidence-sufficiency check (Step 4, spec section 7.3).

Before any model is called: do the retrieved chunks support an answer at all?
If not, abstain with an explanation. Insufficient evidence is never escalated to
a stronger model: a better model cannot answer from evidence that is not there.

Signal: the cross-encoder (reranker) scores of the top chunks. Not RRF scores:
those are rank-based and say nothing about how well a chunk matches. Reranker
scores are logits from one model at one depth, so a threshold is only valid for
the configuration it was calibrated on (`calibrated_for`); using it with another
reranker or depth raises instead of silently mis-gating.

Signals:
    top1      score of the best chunk
    top3_mean mean of the three best (rewards several supporting chunks)
"""

from dataclasses import dataclass

from docylsis.retrieval.search import Hit
from docylsis.tracing import span

SIGNALS = ("top1", "top3_mean")


class CalibrationMismatch(Exception):
    """The threshold was calibrated for a different reranker or depth."""


@dataclass(frozen=True)
class EvidenceDecision:
    sufficient: bool
    signal: float | None   # None when nothing was retrieved
    threshold: float
    reason: str            # human-readable, shown to the user when abstaining


def signal_value(hits: list[Hit], signal: str) -> float | None:
    """Reranker-scored hits, best first."""
    if signal not in SIGNALS:
        raise ValueError(f"unknown signal {signal!r}")
    if not hits:
        return None
    if signal == "top1":
        return hits[0].score
    top = [h.score for h in hits[:3]]
    return sum(top) / len(top)


def check_evidence(hits: list[Hit], *, threshold: float, signal: str, config_key: str,
                   calibrated_for: str) -> EvidenceDecision:
    """hits must come from hybrid_rerank with the configuration named by config_key."""
    if config_key != calibrated_for:
        raise CalibrationMismatch(f"threshold calibrated for {calibrated_for}, used with {config_key}; "
                                  f"run eval/calibrate_evidence.py")
    with span("evidence.check", signal=signal, threshold=threshold, chunks=len(hits)) as attrs:
        value = signal_value(hits, signal)
        if value is None:
            decision = EvidenceDecision(False, None, threshold,
                                        "No passage in your documents matched this question.")
        elif value < threshold:
            decision = EvidenceDecision(False, value, threshold,
                                        "Your documents do not contain enough support to answer this: "
                                        f"the best matching passages scored {value:.2f}, below the "
                                        f"required {threshold:.2f}.")
        else:
            decision = EvidenceDecision(True, value, threshold,
                                        f"Evidence score {value:.2f} meets the threshold {threshold:.2f}.")
        attrs.update(value=value, sufficient=decision.sufficient)
    return decision


def config_key(reranker_name: str, depth: int) -> str:
    return f"{reranker_name}@{depth}"
