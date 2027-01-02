# Which facts make a correction applicable?

**Go for symbolic elimination on identifiable episodes. No-go for the learned selector.** When only one rule fit the public evidence, elimination solved 997 of 1,000 pairs without hurting unaffected orders. The learned selector solved 937 but reduced unaffected accuracy by **4.87 percentage points** (95% interval 2.20–7.93). Learning helped on ambiguous histories, especially single-flag exceptions, at a substantial cost to ordinary orders.

## First reproduce PR #4

On the original two-pass M1 checkpoints and the original 300 failures, both top choices had to be correct after changing one relevant flag. All four independent counts matched exactly.

| Method | Correct pairs of 3,000 |
| --- | ---: |
| RL only (R1) | 11 |
| Corrected command alone (R4) | 39 |
| RL, correction and preservation (R5) | 28 |
| Oracle-key diagnostic | 2,995 |

The diagnostic stores the two failed operating flags and detects a field mismatch from the receipt. On an exact key match it swaps the requested field before calling frozen M1. We supplied the identity of the key by hand. This establishes that M1 can execute a conditional correction if given the right request. The earlier probability metrics agreed exactly with the previous run.

## Six-flag experiment

We drew 50,000 training and 2,000 development episodes shared across three solver and selector initializations. Test used 200 distinct failures per seed. Each world has one deterministic switch between space and ticks. One quarter use a single flag, the rest a conjunction. Test conjunctions use only A+B, C+D or E+F, all withheld as triggers from training and development. Each flag has three values. The previous operating tokens stay constant in M1. Only memory uses the six flags.

Each episode begins with 8–32 successful default orders sampled conditional on ordinary settlement. Fitting uses a scripted default submission. Testing requires M1's greedy default with probability at least 0.60. Two candidate catalogs were skipped before submission. One failed order reveals the settlement field. Of 450 conjunction failures, 427 used two individually familiar trigger values. Of 6,000 matched negative controls, 4,011 had a previously unseen pair of values. A true conjunction cannot have appeared together in prior ordinary successes under a deterministic switch. The reserved pairs can still appear in ordinary histories and all 21 candidates compete at test time.

The memory enumerates the six singletons and fifteen pairs instantiated from the failure. It records public matches and contradictions for each. The shared 8→64→1 ReLU network receives condition size, history length, match count and rate, ordered individual frequencies, positive support and contradiction counts. It sees neither flag identities nor a trigger label. A softmax over candidates determines the total mass matching each query. This mass weights M1's field-swapped distribution, with remaining mass on the ordinary distribution. Symbolic memory uses the same evidence and equal weight on consistent candidates. The frequency heuristic picks one least-observed pair with seeded random tie-breaking.

Ten fixed AdamW epochs (0.003, batch 256) minimize subsequent command cross-entropy on four decisions per training episode. There was no test tuning. At evaluation the selector and M1 stay frozen. Each query batch contains ten applicable orders, ten identical orders with one relevant flag changed, ten with only an irrelevant flag changed and ten independent fresh catalogs balanced by applicability. Queries use new wording, changed target numbers and randomized catalogs with optional aliases. Memory is built before query generation. Unaffected accuracy covers all 15 ordinary requests. No query outcomes feed back.

## One failure, no probe

All 600 episodes. Accuracy and trigger identification are percentages. Action Brier is the mean sum of squared probability errors over three commands. Lower is better.

| Method | Paired | Fresh | Unaffected | Irrelevant change | Trigger | Action Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen M1 | 0 | 49.97 | 99.83 | 0 | — | 1.172 |
| R4 | 0 | 48.88 | 94.16 | 3.43 | — | 1.148 |
| R5 | 0 | 49.35 | 96.96 | 1.92 | — | 1.153 |
| Least observed pair | 44.52 | 73.83 | 94.03 | 50.78 | 33.17 | 0.624 |
| Symbolic | 45.32 | 72.82 | 97.14 | 47.82 | 37.23 | 0.375 |
| Learned | 65.52 | 85.47 | 89.19 | 78.05 | 49.39 | 0.227 |
| True condition | 99.60 | 99.92 | 99.83 | 99.82 | 100 | 0.024 |

R4 and R5 repeat PR #4's four-step updates on isolated copies, including the development-selected preservation weight 10 for R5. They receive the public corrected command. Without flag memory, both halves look identical to M1, forcing zero paired accuracy. This measures the legacy controls under the separate flag interface. It cannot rule out a weight update in a model trained to encode all six flags.

The true-condition oracle solved 100%, 98.8% and 100% of pairs by seed. A separate [audit](../results/conditions/oracle-audit.json) bypassed the entire memory path and passed the correct field straight to M1. All episode scores agreed. The 40 wrong decisions in 24,000 queries were on seed 1, including 35 space and 5 ticks requests.

### Identifiable histories

Only 100 of 600 episodes had one consistent candidate. All were held-out conjunctions. A single flag always has at least five equally consistent two-flag refinements after one failure. Predefined thresholds were 80% paired, 80% fresh and at most one percentage point of unaffected loss versus frozen M1 across seeds.

| Seed | Episodes | Learned paired | Learned fresh | Learned loss (pp) | Symbolic paired | Symbolic fresh | Symbolic loss (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 36 | 95.28 | 98.61 | 4.07 | 100 | 100 | 0 |
| 1 | 33 | 90.00 | 97.88 | 7.07 | 99.09 | 99.70 | 0 |
| 2 | 31 | 95.81 | 99.03 | 3.44 | 100 | 100 | 0 |

Symbolic, least observed pair and oracle coincide here. They pass in every seed and every seed-by-pair cell (9–13 episodes each). Learned paired accuracy trails symbolic by 6.00 points (95% interval −9.90 to −2.70). The selector assigned 12.23% of its probability mass on average to contradicted rules. In all 11 cases with a wrong top rule, a contradicted singleton ranked first. In [seed 0, episode 41](condition-examples.md#seed-0-episode-41), E=0 received 51.93% despite three ordinary successes. The sole surviving rule E=0 and F=2 received 29.12%. The learned score can override conclusive negative evidence. A future test could enforce elimination before learning how to weight survivors.

### Ambiguous histories and a second observation

Each branch starts from the same 500 ambiguous histories. One additional default submission receives a public receipt. The active probe splits the surviving rules as evenly as possible among unused flag vectors. The random probe samples the same pool. Neither branch gets the other receipt. The selector trained only on one-failure episodes. Its probe results test generalization to additional evidence.

| Method | Extra observation | Paired | Fresh | Unaffected | Trigger |
| --- | --- | ---: | ---: | ---: | ---: |
| Symbolic | None | 34.44 | 67.40 | 96.59 | 24.68 |
| Symbolic | Random | 42.32 | 71.76 | 96.81 | 32.92 |
| Symbolic | Active | 60.08 | 80.36 | 97.36 | 49.25 |
| Learned | None | 59.88 | 82.86 | 88.01 | 41.47 |
| Learned | Random | 62.06 | 84.32 | 87.91 | 42.97 |
| Learned | Active | 72.40 | 90.14 | 85.93 | 50.75 |

Active probing uniquely identified 108 rules versus 34 at random. Its paired advantage over random was 17.76 points for symbolic (15.24–20.38) and 10.34 for learned (7.64–12.98). The static frequency heuristic only uses initial success counts and ignores probes.

Before probing, learning gained 25.44 paired points over symbolic (22.22–28.70) on ambiguous episodes. This varied sharply by rule. On 150 singletons the learned selector solved 99.47% of pairs versus 32.33% symbolic. On 350 ambiguous conjunctions it solved 42.91% versus 35.34%, while unaffected accuracy fell to 83.01% versus 95.26%. The learner exploits the distribution of public histories. These results do not establish reliable identification of unfamiliar conjunctions.

## Uncertainty and cost

Trigger identification gives uniform fractional credit for exact top ties. Across all episodes, learned top confidence averaged 64.63% against 49.39% identification, with 15.24 points of ten-bin calibration error. Symbolic calibration error is mechanically zero under this tie convention because truth always survives. Multiclass trigger Brier was 0.582 learned versus 0.628 symbolic. Intervals use 5,000 paired bootstrap draws of entire failure episodes within seed. They condition on these three trained checkpoints.

Using one PyTorch CPU thread, preparing training and development data took 232.87 CPU seconds and fitting all three selectors took 22.20 more. Test evaluation used 140.30 CPU seconds across all methods. Per 40-query episode the ordinary solver cost 16.16 ms, and generating queries and running both field variants cost 27.31 ms. Building memory and masks added 0.74 ms. Scoring and mixing added 0.09 ms symbolic or 0.17 ms learned. Active and random probing added 1.83 and 0.49 ms respectively. R4 and R5 took 63.76 and 110.65 ms with cached query inputs. These are shared and incremental costs. They exclude PR #4 pretraining, baseline reproduction, a separate oracle audit and a prior 139.88 CPU second evaluation pass. Repeating the test with extra logging of contradicted hypotheses reproduced all 600 episodes’ metrics exactly.

[Reproduce on CPU](../README.md#conditional-memory-after-one-failure) · [Five examples](condition-examples.md) · [Raw records and summaries](../results/conditions). Summary arrays give mean, lower and upper 95% limits. The experiment assumes a known switch operation, a complete finite hypothesis class and truthful deterministic receipts. It tests condition selection and reuse within this setting. General retrospective reasoning and robustness to noisy receipts remain unverified.
