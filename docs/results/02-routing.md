# Experiment 2: adaptive routing

## Defined before running

Written and committed before the first full run; the run records its git SHA.

**Change from the spec (approved 2026-12-08):** the spec's remote tier is Claude through the Anthropic API. Without API credit, the strong tier is **qwen3.5:9b on the same machine** (Ollama, thinking off, 8,192-token context, partly on CPU), placed in the router's remote slot (`remote_backend = "ollama"`, decision note 029). The question the experiment answers is the same: how many questions can the small fast model handle, and what does sending only the rest to the strong model cost in quality and latency. Cost is measured as strong-model tokens and seconds, not dollars. The Claude client stays in the code and its tests.

**Arms** (same retrieval, evidence gate, verifier and sanitizer in every arm; the gate abstains before any model call, in every arm, so no arm is credited for it):

| arm | small model qwen2.5:3b | strong model qwen3.5:9b |
|---|---|---|
| always small | every question | never (no escalation) |
| always strong | never | every question (`force_remote`) |
| adaptive | router rule 5 (straightforward, one document) | router rules 3-4 (comparison, multi-step, several documents), plus one escalation after a small-model `invalid_output` or `verification_failed` |

**Questions:** the 52 gold questions over the 50-contract corpus, none marked sensitive. **Test split (21) is primary**; dev (31) is reported too, but the router rules were tuned on dev. One run per arm (temperature 0, seed 0).

**Correctness (automatic):**
- unanswerable: correct if the system abstains.
- answerable: correct if it answers and the claim texts and quotes contain at least half of the key tokens of the gold answer. Key tokens are numbers and content words (stop words removed, plural "s" ignored; "thirty (30)" gives both "thirty" and "30").
- an abstention on an answerable question is wrong.

**Human check:** 20 answered outputs sampled at random (seed 0) across arms, labeled correct or wrong by hand without seeing the automatic label. Agreement with the automatic scorer is reported; if it is below 80%, the automatic numbers are reported as unreliable.

**Other metrics per arm:** citation hits gold evidence (an answered question cites the gold document and page), abstention rate, end-to-end latency mean and P95 including failed small-model attempts and model loading, % of model calls on the small model, escalation rate, strong-model input and output tokens, strong-model seconds.

**Main comparison:** adaptive vs. always strong on correctness (paired bootstrap 95% interval), and the share of strong-model tokens and seconds adaptive saves.

**Sensitive documents (deterministic pass or fail, separate workspace):** 6 contracts from the multi-document questions, 3 uploaded as sensitive (FTE Networks, Corio, Berkshire Hills) and 3 not (Sibannac, Cyberian Outpost, BlueRock). Every gold question about these 6 runs in the adaptive arm. Pass: no prompt sent to the strong tier contains a chunk of a sensitive document. Questions that touch a sensitive document must stay on the small model.

**Limits known in advance:** the strong tier is a 9B model, not a frontier model, so the quality gap between tiers is smaller than with Claude; it shares this laptop's GPU and CPU with the small model, so its latency includes model swapping. 21 test questions give wide intervals. No random or oracle routing baselines (spec).
