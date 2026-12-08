# 019 Evidence-sufficiency check

- **Problem:** decide, before any model call, whether the retrieved chunks can support an answer; if not, abstain with an explanation instead of letting a model guess. Never escalate insufficient evidence to a stronger model (spec 7.3): a better model cannot answer from evidence that is not there.
- **How it works:** `src/docylsis/routing/evidence.py`. Signal from the reranker scores of the Ask-mode hits: `top1` (best chunk) or `top3_mean`. Below the threshold, or nothing retrieved, the decision is "insufficient" with a human-readable reason that names the score and the threshold. The threshold carries the configuration it was calibrated for (`reranker@depth`); using it with another reranker or depth raises `CalibrationMismatch`, because logits from different configurations are not comparable (spec 7.3). Span `evidence.check` records signal, value, threshold and decision. Calibration: `eval/calibrate_evidence.py` runs Ask retrieval on dev, tries every midpoint between observed values, and keeps the threshold with the best balanced accuracy (mean of answer rate on answerable and abstain rate on unanswerable), ties to the lower threshold.
- **Why balanced accuracy:** dev has 23 answerable and 8 unanswerable questions; plain accuracy would reward never abstaining. Ties go to answering, because a wrong abstention on a question whose evidence was retrieved is a visible failure.
- **Alternatives:** RRF score as the signal (rank-based, carries no match strength: rejected by the spec); an NLI model or an LLM judging "does this passage answer the question?" (stronger but slower; future work); no gate, leaving abstention to the generator's prompt and the verifier (later steps keep both anyway).
- **Test:** `tests/test_evidence.py`: signals, inclusive threshold, empty retrieval, configuration mismatch refused, span; hand-computed precision, recall and balanced accuracy; sweep tie-breaking.
- **Dev result** (`evidence-20261207-172215-c303`, 31 questions, 8 unanswerable):

| signal | threshold | balanced acc. | abstention precision | abstention recall | answerable abstained (evidence was in top 5) |
|---|---|---|---|---|---|
| top1 | 3.389 | 0.64 | 0.35 | 0.75 | 11 (6) |
| **top3_mean** (chosen) | **0.776** | 0.64 | 0.38 | 0.62 | 8 (4) |

- **What the numbers say:** the reranker score is a weak sufficiency signal (0.64, where chance is 0.5). It measures topicality, not answer presence: unanswerable questions name their contract and a clause type, and the contract often has related text (q051 asks how long EcoScience's warranties last; the contract has warranties but no duration; top1 5.88). On the answerable side, four of the eight abstentions had no evidence in the top 5, so no correct answer was possible there anyway; four (q004, q027, q035, q036) are real losses.
- **Limits:** 31 questions; with 8 unanswerable, precision and recall move by 0.12 per question. The gate is a cheap first filter; the generator prompt ("answer only from the context, else say so") and the deterministic verifier remain the other two layers. Report on the test split once, at the end, with the threshold fixed.

## Re-check after Experiment 3 (2026-12-08): short documents

- **Problem found:** the security experiment's benign documents (3-4 short sections, one relevant) were never answered: `top3_mean` averages the relevant section's score with two unrelated ones near -10. The top section scored up to 9.97. Long CUAD contracts, where several sections score alike, hide this.
- **Tried:** `top1`. On dev the two signals were tied (balanced accuracy 0.636 vs. 0.639; `top3_mean` had been chosen by that margin). Calibrated `top1` on dev (`--signal top1`, threshold 3.389), then applied it once to the untouched test split.
- **Result (test, 21 questions, 4 unanswerable):** `top1` balanced accuracy 0.70 (6 answerable refused), `top3_mean` 0.79 (3 answerable refused); both refused 3 of 4 unanswerable. Runs `evidence-20261208-114238-ee40` and `evidence-20261208-114345-9657`.
- **Decision:** keep `top3_mean` (0.776). It was chosen on dev and the held-out test confirms it on the data we measure. Choosing a new rule now, such as "top1 or top3_mean", would be tuning on the test split.
- **Known limitation:** documents with a single relevant short section may be refused. A fix needs its own dev data with short documents (and a fresh test split) before it can be chosen honestly.
- `eval/calibrate_evidence.py --signal` now lets the dev calibration use a named signal, recorded in this note.
