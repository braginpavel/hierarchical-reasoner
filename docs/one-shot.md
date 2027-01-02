# One failure, three separate tests

**Investment decision.** A verified target can change this student's behavior substantially. The current model also applies the correction where it hurts. Hierarchical reflection yielded no better proposals in this CPU study. Further work should first demonstrate context specificity and teacher accuracy on a small blinded panel. The data do not justify a large training run.

## Reproducing PR #2

At commit `ea08219` all 42 existing tests passed. Switching plans changed implementation validity on 0/600 projects. A script using just the current observation and menu solved 6,000/6,000 held-out projects at 9, 16, 24 and 32 steps. There were 989 distinct pre-profile observation strings for which choosing the first strategy received conflicting labels. All 50 inspected rows had empty assumptions and only scalar forecasts. The flat and hierarchical teachers used 39,904 and 67,490 tokens respectively. Sampled transfer was zero for every arm on six paired sources.

A publicly grounded strategic correction on processing seed 2 moved probability from 0.127074271 to 0.127074361. This reproduces a very weak signal. The review's exact 0.0949450 starting probability was not reproduced. See [reproduction](../results/reproduction.json) and [legacy trial](../results/legacy.json).

## Learning from a known correction

Each test run collected one failure for each of 100 independent source seeds 20000–20099. Each family × failure-type cell supplied 11 or 12 orders. The deterministic diagnostic teacher identifies the sole plan within two visible limits, the specified implementation setting or the missing diagnostic. Failed submissions and three legal actions guarantee one distinct incorrect alternative. All 27 family, type and target combinations have rule tests. No source was excluded for lacking a legal third action. Rejection sampling skipped 49 successful draws for the menu head and 61 for the decoder. Different policies can select different failures, so only within-run arm differences are paired.

The student is reset to initialization 0 with fresh AdamW state for each arm. R0 remains unchanged. R1 uses RL, R2 adds the correct target, R3 adds the incorrect target, R4 uses only the correct target. Updated arms take the same number of steps. Repeated RL steps use a clipped probability ratio, a fixed advantage and the original terminal return. Retrospective loss is weighted negative log probability with weight 0.8 times the coefficient. Environmental rewards are untouched. Replay forces recorded concept draws through the decision prefix, and the LM, selectors and banks stay frozen.

Each order has one free decision and three forced steps. Its corrected-action probability equals exact project success conditional on the concept draws. Ten unseen related orders rephrase or compose the rule. Ten unrelated maintenance controls reuse the menu with a different required action. All arms use the same probes and concept draws. This tests narrow generalization with a strong same-action control. It cannot establish multi-step strategic reasoning.

### Held-out results with the development-selected menu head

All entries are changes in probability. Brackets show 95% percentile bootstrap intervals from 5,000 resamples of **source episodes**, keeping each source's probes and treatments together. The [full results](../results/corrections.json) include win intervals, log probabilities, the other legal actions, per-arm means and costs.

| Comparison | Source mean [95%] | Source median [95%] | Source wins | Related mean [95%] | Same action on controls |
| --- | ---: | ---: | ---: | ---: | ---: |
| R2 − R1 | .202 [.181, .223] | .209 [.178, .224] | 100% | .194 [.173, .213] | .197 |
| R2 − R3 | .357 [.326, .387] | .348 [.332, .405] | 100% | .343 [.314, .373] | .349 |
| R4 − R0 | .310 [.286, .333] | .337 [.321, .347] | 100% | .299 [.276, .321] | .300 |

**Does a correction change behavior?** Yes. After the first optimizer step the R2 − R1 median was .0483 [.0339, .0522]. After four steps on that same failure the median exceeded .01 and the win rate exceeded 80%. R4 alone also changed the intended distribution.

**Is incorrect supervision worse?** Yes on source and related orders. R3 gave .218 mean related success versus .561 for R2. The ordering reversed on controls, where R3 gave .392 and R2 gave .217.

**Does the lesson transfer selectively?** The specificity criterion failed. Relative to RL alone, related improvement minus the increase in that same action on controls was **−.00314 [−.00404, −.00223]**. Correct-action probability on controls fell by .0986 [.0884, .1086]. The data support a broad preference for the reinforced action. The four positive diagnostics do not compensate for this failure.

### Why the original update was weak

[Decoder results](../results/decoder.json) use temperature 12, learning rate .0003, coefficient .5 and one step. R2 beat R1 on 92% [86%, 97%] of failures, with median gain **3.73 × 10⁻⁷** [2.91 × 10⁻⁷, 5.07 × 10⁻⁷], far below .01. Related mean gain was 4.40 × 10⁻⁷ versus 5.48 × 10⁻⁷ on controls.

- **Gradients reached memory.** Mean weighted retrospective gradient norms were .000313 on direct memory parameters and .000615 on the bridge input projection. The mean log-probability gradient norm at the prefix was .00117. Zeroing the prefix changed the decoder distribution by only .0000494 mean total variation. The menu head gave .119 on its own test set.
- **Length and temperature interacted.** On the same seven development prefixes with unequal command lengths, the shortest command received .999, .888 and .628 mean probability at temperatures 1, 4 and 12. Rescaling average token log likelihood to the mean command length gave .424, .357 and .339. This [rescoring diagnostic](../results/length.json) leaves training unchanged. Lowering temperature alone saturated the decoder.
- **RL dominated.** Mean critic norm was 5.78 versus .0020 for weighted retrospective gradients. RL and retrospective gradients had negative dot products in 66/100 trials, with mean cosine −.065. First-step R1/R2 and R2/R3 AdamW update cosines were .967 and .936. Even contradictory labels produced similar changes. These measurements do not identify AdamW as the sole cause.
- **Clipping was insufficient to explain it.** On nine development orders the average clipping multiplier was .173. Removing clipping changed median gain from 3.87 × 10⁻⁷ to 3.58 × 10⁻⁷. Removing the critic gave 1.55 × 10⁻⁶. Sixteen steps gave 6.14 × 10⁻⁶.

The [15 development settings](../results/development.jsonl) cover learning rates .0003/.001/.003, coefficients .5/2/10, temperatures 1/4/12 and 1/4/16 steps, using seeds 1000–1008. Selection maximized median source gain plus mean specificity, using one related and one control prefix per source. With other settings held at the one-step decoder defaults except temperature 1, changing to the menu head moved the development median from 4.19 × 10⁻⁹ to .00559. The selected setting used temperature 1, learning rate .001, coefficient 2 and four steps. The small development panel and single initialization limit extrapolation. The optional head projects frozen LM action states and the recurrent soft prefix into a shared space and normalizes scaled cosine scores over legal actions.

## Benchmark validation

[Validation](../results/workflows.json) used 100 feasible two-input projects per family at 13, 16, 20 and 32 interactions, 100 memory pairs per family, and 100 infeasible fixtures per family. For 55% of feasible projects **in every family**, two plans succeeded and swapping just the layouts broke both. This exceeds the 50% target. The same seeds across families share the resource-mode draw. Tight modes can make a wrong plan irreparable.

| Family | Uniform | Current observation | History | Oracle | Current on pairs | History on pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Processing | 2% | 14% | 100% | 100% | 50% | 100% |
| Algorithms | 3% | 25% | 100% | 100% | 0% | 100% |
| Allocation | 3% | 13% | 100% | 100% | 50% | 100% |

The scripted current-observation baseline defaults missing facts and can be weak. The stronger evidence is structural. Both members of each pair require the same unique strategy. Their earlier notices differ, then identical layout observations and menus require mutually exclusive actions. A deterministic memoryless policy cannot solve both. The benchmark requires retaining information and coordinating levels of decisions. A history-aware script solves all feasible fixtures, so explicit hierarchical *reasoning* is not proven necessary. The oracle solved zero infeasible fixtures, reported separately. Tests also cover recoverable faults, irreversible errors, both kinds of error together and an exogenous outage after correct decisions.

**Attribution.** Before profiling, three tight worlds each have probability 1/7 and the flexible world has probability 4/7. The evaluator enumerates legal continuations. Profiling allows a different continuation per revealed world. Skipping it requires one continuation across all compatible worlds. An irreversible handoff mismatch allows pruning dominated suffixes. The audit reports realized score separately from optimal expected success and cost-adjusted value, equal to expected (reward + 1) / 2. Mistakes and useful alternatives use strictly improving value. A separate field records alternatives improving success. Local implementation violations after a fatal strategy remain visible. Identical information gets identical values even when realized outcomes differ. Oracle calls on source projects occur only in the post-update audit.

## Does parent feedback improve corrections?

The [matched experiment](../results/hierarchy.json) used 12 failures, four seeds × three families, with **one** independent update per arm and one unseen composite project per source. Each arm started from the same model. Success mass sums all winning action paths under full legal menus, conditional on a common frozen concept sampling stream. The pre-update mean was .07193. No proposed correction was executed to construct a training label.

| Arm | Mean held-out change | Change per 1,000 LM positions | Teacher tokens | Changes proposed |
| --- | ---: | ---: | ---: | ---: |
| A · RL | −.003105 | −.000374 | 0 | 0 |
| B · indiscriminate | −.001092 | −.000014 | 934,094 | 60 |
| C · flat | −.001983 | −.000024 | 937,634 | 16 |
| D · hierarchical | −.001983 | −.000024 | 937,634 | 16 |
| S · shuffled parents | −.001983 | −.000024 | 937,634 | 16 |

All arms shared 182 source interactions and 82,360 collection positions and used 34,145 training positions each. Efficiency averages per-source change divided by collection, reflection and training cost, excluding evaluation. Timings are machine-specific. C/D/S each used 216 teacher calls with a per-source token ratio of 1.00. B also imitates the recorded action on 12 decisions without an admissible change. Unknown limits cannot justify a plan swap.

The student predicts capacity overflow, missed deadlines and success from the chosen command and current prefix **before** stepping. Assumptions express those predictions. Earlier evidence comes from prefix similarity. A frozen random one-layer GPT-2 chooses an evidence step, a contradicted prediction or none, then a verdict and action. The transcript, proposal vocabulary and confidence cap are shared. C gets empty parent slots, D gets the two outer verdict codes, S gets codes from another family. Shuffling changed the codes for only 6/12 traces. The constrained choices and confidence scores are unverified hypotheses.

C, D and S proposed identical actions. Each detected 6/16 execution mistakes with 37.5% precision and recall. They proposed no strategic or information revisions, leaving precision undefined and recall at 0/3 and 0/2. Of 16 changes, six improved expected reward, two improved expected success, and five targeted children blocked by a parent error. They revised 17.6% of correct decisions. Brier score against an improving alternative was .247. D minus C transfer was −2.38 × 10⁻⁹. Small confidence differences can change gradients. There is no evidence here of a hierarchy advantage.

## What warrants further compute?

The student can be tested further on CPU with several initialization seeds, deliberately reversed rules and held-out action vocabularies. The first requirement for scaling is a positive related-minus-control effect with limited control damage. A capable pretrained teacher is needed to evaluate semantic diagnosis, contradiction handling and whether the compressed parent channel helps. Test its proposals against a blinded audit before training students. Larger pretrained students, long contexts and repeated full-project comparisons motivate a GPU. The tiny random models cannot answer those questions.
