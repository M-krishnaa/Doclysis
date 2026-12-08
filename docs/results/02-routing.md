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

## Results

Run `routing-20261208-150524-4af8`, git `a4e1fd2`: `uv run python -m eval.run_routing`, 64.5 minutes. One run per arm, 52 questions each (temperature 0).

*Changed during the run (not the criteria):* the first full run crashed after 88 of 156 questions, when a Qdrant search hit the client's 5 s timeout while the 9B model filled RAM (1.4 of 15.7 GB free). The runner now saves each question as it finishes and resumes, and the Qdrant timeout is 30 s (commit `a4e1fd2`). The run was restarted from the beginning; scoring was not changed.

### As pre-registered (automatic scorer)

| arm | correct, test (21) | correct, dev (31) | correct, all (52) | strong-model calls | strong tokens in / out | latency mean / P95 |
|---|---|---|---|---|---|---|
| always small (3B) | 7 (33%) | 12 (39%) | 19 (37%) | 0 | 0 / 0 | 18.3 / 11.5 s * |
| always strong (9B) | 11 (52%) | 16 (52%) | **27 (52%)** | 33 | 58,190 / 4,760 | 26.0 / 75.5 s |
| **adaptive** | 9 (43%) | 13 (42%) | **22 (42%)** | **13** | **20,282 / 1,567** | 25.9 / 65.4 s * |

\* Includes q016, see below. Latency is end to end per question, including failed small-model attempts and model loading; the evidence gate (19 of 52 questions, the same in every arm) abstains in about 1.5 s.

Paired bootstrap, 95% intervals, all 52 questions: always strong minus always small **+0.15 [+0.02, +0.29]** (the only clear difference); adaptive minus always strong -0.10 [-0.19, +0.02]; adaptive minus always small +0.06 [-0.04, +0.15]. On test alone: adaptive minus always strong -0.10 [-0.24, 0.00].

**Hand check:** the 20 sampled answers were labeled by Claude (Opus 5.5) at the user's request, not by a person: a different model family from the Qwen models being judged, but not the independent human check pre-registered. Agreement with the automatic scorer: **18 of 20 (90%)**, above the 80% bar. Both disagreements are the scorer being too lenient (q002: the answer gave the agreement's effective date, and "Effective Date" is in the gold answer; q006: a clause about sublicensing names, not assignment), so the automatic numbers slightly overstate every arm. Labels: `eval/runs/routing-20261208-150524-4af8-labels.csv` (not committed).

### Found after the run (post-hoc)

**q016 and a deadline bug.** q016 took 678 s in the small arm and 446 s in the adaptive arm (a 429 s strong-model call after escalation), against deadlines of 120 s and 300 s. The Ollama log shows the small-model request held open for 11 min 10 s. Our client checked the deadline only after non-blank streamed lines; a stalled server sending only blank keep-alive lines bypasses it (the best explanation found; the stall itself was not reproduced). Fixed after the run: the deadline is checked on every line, with a test that fails without the fix. Both q016 calls ended as `invalid_output`, so correctness is unaffected; latency is. Without q016:

| arm | latency mean / P95, all 52 | strong-model seconds |
|---|---|---|
| always small | **5.3 / 11.5 s** | 0 |
| always strong | 26.4 / 75.7 s | 1,244 |
| adaptive | **17.7 / 65.4 s** | **580** |

**Where adaptive's answers come from.** Of the 33 questions that passed the evidence gate, 20 (61%) were answered or refused by the small model alone. The router sent only 3 questions straight to the strong model (two "multi-step" wording matches, one comparison; 1 correct). The other 10 strong calls were escalations, all after the small model's answer failed verification; 5 of the 10 produced a correct answer. **Escalation, not the routing rules, carries the adaptive arm's gain over the small model.**

**The strong model declines more.** always strong answered 21 questions and declined 7 ("the sources do not answer this"); adaptive answered 28. The 9B model is more cautious; on unanswerable questions this helps (always strong abstained on 11 of 12, adaptive and always small on 8 of 12).

### Sensitive documents (deterministic): PASS

6 contracts in their own workspace, 3 uploaded as sensitive. 17 gold questions about them ran in the adaptive arm. **0 sensitive chunks were sent to the strong tier.** Privacy kept 10 of the 17 questions away from the strong tier (routed local or escalation refused because the context held a sensitive chunk); the strong tier was still called twice, for questions whose context held no sensitive chunk.

### What this means

- **Adaptive routing kept most of the quality for about a third of the strong-model cost:** 22 vs. 27 correct (81% of always-strong), with 61% fewer strong-model calls (13 vs. 33), 65% fewer strong-model input tokens and 53% fewer strong-model seconds, and a mean latency of 17.7 s vs. 26.4 s (q016 excluded). The quality gap is not significant at n = 52 (interval just includes zero) but points against adaptive.
- **The strong model is better than the small one** (+15 points, the only significant difference), so the tiers are worth separating.
- **The routing rules themselves did little:** 3 direct strong routes, 1 of them correct. Escalation on failed verification is what works: the verifier doubles as the signal for when to spend more.
- With an API model the same shares apply to tokens and therefore dollars: about 65% less spend than always remote, on this question mix.

### Limits

52 questions, one run, one corpus; the strong tier is a 9B local model, so the quality gap to a frontier remote model would be larger and the value of escalation probably higher; both tiers share one GPU and 16 GB RAM, so strong-model latency includes CPU offload and model swaps; the hand check was done by Claude, not a person; the automatic scorer is slightly lenient; no random or oracle routing baselines (spec).
