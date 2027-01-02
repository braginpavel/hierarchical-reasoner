# Can a competent student learn a conditional exception from one failure?

**No-go for both retrospective treatments.** A student with 99.85% held-out accuracy on the basic rules learned a strong preference for the corrected action. Almost all of the increase persisted when a single operating flag made the action wrong. Preserving old distributions reduced forgetting, with little improvement in specificity.

## Reproduction and fixes

At merge `85b981a`, 60 tests passed. [Four initializations and 400 failures](../results/context/historical.json) reproduced the independent results. Relative to RL alone, the reinforced action gained 0.22703 on the source and 0.22513 on the counterfactuals. It increased in all 800 counterfactual cases. The greedy action was constant across requirements in 394/400 groups before and 398/400 after. Different implementation commands yielded identical recovery states and probabilities. Of 16 hierarchical changes, 14 cited only earlier evidence.

The shared input builder now includes the last executed action, reward and current observation with its feedback. Tests distinguish delayed recovery states under identical observed histories, teach different recovery choices on a two-step fixture, reproduce behavior probabilities and check that future mutations cannot change past logits. A preliminary attempt to train the long workflow pair directly for 80 steps stalled near 50%. The two-step learning test does not establish reliable long-horizon recovery.

Workflow revisions separate prior context from measured after-action contradictions. The validator checks timing, public measurements, prediction polarity, the assumption, grounding and original menu. A valid contradiction does not verify its proposed remedy. The optional second pass carries child conflicts back to the parent. In a [two-failure smoke run](../results/context/two-pass.json), flat, hierarchical and shuffled review each used 72 calls and 314,636 tokens, with identical proposed actions. **No hierarchy claim** follows from this random teacher.

## Can the student distinguish contexts?

Each public catalog has three commands with distinct space and time ratings. Both columns use the same three numbers in different orders. Matching a number alone leaves two candidates. The requested field and value select exactly one. Command order is shuffled independently. A triple changes only the requested value. The policy sees no seed, case ID or answer. All nine combinations of project family and decision type are represented. They share a contract-matching task. The benchmark is intentionally narrower than general planning.

Training, development and test use distinct generators by namespace and wording. Half the 432 test decisions per seed use reserved family × decision type × field × operating mode combinations. Half present the requirement two actions earlier. Tests change irrelevant line tags, menu order and action names. Each seed starts with a random frozen LM and frozen concept parameters. The small fixed-language word tokenizer is shared across models. Training uses action cross-entropy plus 0.5 times each of two auxiliary cross-entropies reconstructing the public field and number from the prefix. No exception targets enter foundation training.

**One pass over 10,000 independent orders**, mean across initializations 0, 1 and 2. A seed passes at 90% overall, 80% in every family, 75% complete triples and greater total variation for relevant changes than for irrelevant ones. Full curves include entropy, 10-bin expected calibration error, costs and sensitivity at all five [checkpoints](../results/context/foundation.jsonl).

| Model | Accuracy | Complete triples | Reserved rules | Delayed | Passing seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| M0 original menu head | 49.2% | 1.9% | 48.1% | 48.6% | 0/3 |
| M1 observation and prefix | 96.0% | 88.4% | 95.7% | 95.8% | 2/3 |
| M2 candidate attention | 88.3% | 72.0% | 88.3% | 84.4% | 2/3 |
| M3 current observation only | 65.9% | 47.7% | 66.0% | 33.3% | 0/3 |

M3 scored 98.5% on immediate decisions. Its failure on delayed triples demonstrates the value of history here. M0's [auxiliary readout](../results/context/readback.jsonl) recovered both requested fields on 92.9% of decisions despite 49.2% policy accuracy. Action scoring therefore contributed to the failure. The heads differ in several ways, including position preservation and centering, so the comparison cannot identify a single responsible layer.

[One-pass M1 ablations](../results/context/ablations.jsonl) achieved 40.7% with only the action head trainable, 58.6% with that head frozen, 63.7% without memory writes, 88.6% without retrieval and 36.4% without the auxiliary recall loss. Halving width from 16 to 8 yielded 60.6%. Capacity and representation training matter for acquiring the task. This does not show that increasing width would solve selective transfer.

**Go for the gated M1 experiment.** Initial [development](../results/context/development.jsonl) runs varied by seed. M1 was stronger than M2 on development. A second pass over the same examples at a lower learning rate passed on all three seeds. This protocol was selected before inspecting test scores. It reached 99.85% test accuracy, at least 98.61% in every family and seed, 99.54% complete triples and 99.69% delayed accuracy. Mean total variation was .938 for relevant changes versus .0039 for line tags. Only this two-pass checkpoint family went into the adaptation experiment.

## Does one correction teach the exception?

In foundation training, cold and remote conditions occur separately and neither affects the rule. In the new joint condition, settlement uses the other resource field. Each failure supplies one public receipt naming the billed field. The diagnostic teacher matches the receipt and requested value to the original menu. It supplies the corrected command, with no explicit rule about future applicability.

Each seed supplied 100 independent greedy failures. The student had to choose the ordinary answer with at least .60 probability. Mean confidence was .945. Five prefixes were excluded before execution. Each accepted source was executed once. All arms restored the same checkpoint and fixed concept draws. R0 did nothing. R1 used a clipped policy-ratio surrogate on the recorded greedy failure with zero baseline. R2 added correct cross-entropy weighted 1.6. R3 used the distinct third action. R4 used only the correct target. R5 added preservation to R2. All updated arms used four AdamW steps at .001, fresh optimizer state and gradient norm cap 1. Greedy selection introduces bias, so these results apply to the controlled update protocol.

Each source has ten related orders retaining the exact corrected command, ten paired controls changing one operating flag, ten mastered other-family orders, ten renamed variants and ten additional fresh catalogs with varying requirements. All probabilities use the full legal menu. **Specificity** subtracts the reinforced-action increase on the paired controls from the gain on the related orders.

| Mean change relative to RL | R2 correct | R5 correct + preservation | Criterion |
| --- | ---: | ---: | --- |
| Source wins | 299/300 | 268/300 | ≥80% |
| Corrected source probability | +.3070 | +.2895 | |
| Related correct probability | +.2830 | +.2462 | ≥.03 |
| Reinforced action when wrong | +.2788 | +.2411 | |
| Specificity [95% interval] | +.00421 [.00117, .00790] | +.00507 [.00210, .00868] | ≥.03 and lower bound >0 |
| Unrelated correct probability | −.02883 | −.00539 | ≥−.01 |
| Renamed actions | +.2660 | +.2167 | |
| Fresh catalogs | +.0292 | +.0130 | |
| Related advantage over R3 | +.4840 | +.4472 | >0 |

R2 failed specificity and retention. R5 failed specificity. The paired means have positive specificity in all seeds, with upper confidence limits well below .03 overall. R4 alone also gave low specificity (+.00433). On matched controls, the probability of the actually correct action fell .190 for R2 and .150 for R5 relative to RL. Large gains on nearby variants coexist with weak generalization to fresh catalogs.

| Subgroup | Sources | Related R2 | Specificity R2 | Related R5 | Specificity R5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seed 0 | 100 | .247 | .0088 | .234 | .0108 |
| Seed 1 | 100 | .308 | .0014 | .240 | .0015 |
| Seed 2 | 100 | .294 | .0025 | .265 | .0029 |
| Processing | 102 | .284 | .0036 | .254 | .0047 |
| Algorithms | 99 | .277 | .0019 | .238 | .0022 |
| Allocation | 99 | .288 | .0072 | .246 | .0083 |

[Paired effects and costs](../results/context/summary.json) are reported separately. Intervals use 5,000 paired bootstrap resamples of whole sources within each fixed seed. Intervals describe source variability, with limited evidence about new initializations. Wall times reflect concurrent CPU runs.

**Preservation.** R5 minimizes mean KL from the frozen pre-update policy to the updated policy on 16 unrelated training prefixes sampled from the last 128 immediate training orders. Replay reconstructs the deterministic stream, with no labels or evaluation data. Selection on 36 development failures maximized specificity plus a penalty for retention below −.01. Coefficients .1, 1 and 10 gave development retention changes of −.0305, −.0202 and −.0020. The selected 10 improved test retention over R2 by .02344 [.01950, .02764] but reduced related improvement by .03686. Its retention interval versus RL [−.01066, −.00027] straddles the tolerance. Both R2 and R5 processed 652,800 extra cached positions, with zero KL weight in R2. Replay took about 27 seconds in each arm. Frozen features were encoded once and shared.

## Interpretation

An exploratory pre-update check changed the requested resource and flipped 648/648 greedy choices across seeds. Switching from cold-local to cold-remote changed just 1/648. The operating flags had never governed a foundation answer. The student learned the task while showing little behavioral sensitivity to those flags. The result rules out lack of basic competence as a sufficient explanation here. A single corrected command is compatible with many rules. It does not identify which combination of facts should govern future behavior.

**Next experiment.** Teach some operating conditions to matter during foundation training while withholding the target interaction. Compare action-only supervision with a public, explicit applicability condition on fresh seeds. Keep the matched controls and the specificity gate. These experiments can still run on CPU.
