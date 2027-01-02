> Historical PR #2 benchmark. The [current study](../README.md) revises the grading of skipped diagnostics. Reproduce these historical measurements at ea08219.

# Hierarchical concept reasoner

**Can one failed project teach an agent to make better decisions on unfamiliar projects?** The experiment compares four updates on the same recorded failure. The student never runs a proposed repair on the source project. Its primary outcome is the change in success rate on new, structurally different projects per failure used for training.

The CPU experiment found **no improvement in sampled transfer**. Its frozen student LM and reflector were randomly initialized. This is a test of the experimental design. The central hypothesis with a capable pretrained teacher remains open.

## Reproduce on CPU

From the repository root, use Python 3.11+ in a virtual environment. The following commands use the Linux CPU wheel. After dependency installation the experiments are offline.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
export PYTHONPATH=src
pytest -q
python scripts/transfer.py --seeds 42 43 --probes 2 --enumerate-paths > paired.jsonl
python scripts/report_transfer.py paired.jsonl
python scripts/transfer.py --seeds 44 45 46 --probes 2 > additional.jsonl
python scripts/transfer.py --impossible --seeds 42 --probes 1 --save-dir weights > impossible.jsonl
python scripts/report_transfer.py impossible.jsonl
```

Omit `--enumerate-paths` for a faster sampled run. `--log sources.jsonl` appends the original training trajectories once each. Keep logs and checkpoints private. Standard output contains a JSON object for each arm including hypotheses, costs, losses, before/after scores and independent audits. The report checks pairing by seed, family, source and shared baseline. Use one run per file.

### Local Transformers training

```bash
PYTHONPATH=src python scripts/transfer.py --lm /path/to/local/causal-lm \
  --config configs/tiny.toml --temperature 1 --seeds 42 43 --probes 4 \
  --save-dir weights --log sources.jsonl > results.jsonl
```

The same frozen LM performs reflection unless `--teacher /path/to/local/teacher` is set. The CPU default without `--lm` uses the project's TinyLM and a one-layer random GPT-2 teacher with byte tokens. A local teacher needs distinct single-token A–G labels, an EOS token and enough context for the complete observed trace. Overlong inputs raise an error. The optional external adapter in `training/retrospective.py` requires explicit enablement and a caller-supplied transport. No external service is contacted by these commands.

- `--config` takes TOML fields from `Config`. An empty TOML file selects the research defaults. The tiny configuration makes CPU experiments inexpensive.
- `--schedule` accepts TOML fields from `Schedule`. Relevant fields are `lr`, `gamma`, `entropy`, `critic`, `retrospective`, `cap`, `window`, `capacity` and `clip`. The controlled study disables prediction and bank updates.
- `--checkpoint` loads a full prototype checkpoint or an arm saved by this script. Arm files contain the reasoner and bridge, including selector and bank weights, without the base LM. Use the same LM, config and temperature when reloading. The study starts fresh optimizer state per arm. Use a fresh output directory to avoid overwriting runs.
- For an authorized GPU run, install the `gpu` extra and add `--device cuda:0 --quantized` for 4-bit student weights. A separate teacher loads unquantized. The implementation shares one frozen LM by default, restores trainable weights between arms and backpropagates one command at a time. **Fit in 24–32 GB and GPU throughput are unverified.** Long teacher prompts, full-vocabulary logits and candidate decoding can dominate memory.

## Project simulator

The bounded Python state machine in [projects.py](../src/reasoner/envs/projects.py) exposes only observations and legal commands. It has no shell, file, network or dynamic code interface. All tasks allow two high-level strategies with opposing space and time costs. A single optional `CALL profile` reveals the actual limits before commitment. A feasible project has a tight budget favoring one strategy. An intentionally impossible project has zero resource capacity. Both look alike before profiling.

| Family | Training structure | Unseen structure | Implementation choices |
| --- | --- | --- | --- |
| Processing | One file | Multiple sources sharing a bus with separate frame boundaries | Chunk size and handling partial frames |
| Algorithms | Deduplication within a run | Cross-run join with duplicate multiplicities | Sort direction and distinct, paired or Cartesian output |
| Allocation | Independent jobs | Fork/join with a required barrier | Deadline-sensitive dispatch order and retry reservation |

For example, one legal program is

```text
BEGIN processing
CALL profile
CHOOSE streaming
BEGIN implementation
CHOOSE chunk_4
CHOOSE keep_tail
END
END
SUBMIT
```

BEGIN and END are forced grammar steps. Strategies, diagnostics and implementation choices are sampled. The default horizon is eight actions without a profile or nine with one. `--budget` accepts 9–32 and adds implementation checks to fill the longer workflows. The result arrives at submission. All constraints must pass. Training rewards are +1 for success, −1 for failure and zero otherwise. The terminal observation reports consumption, actual limits and aggregate checks passed. It gives no decision labels. These are synthetic resource and correctness constraints, without wall-clock execution of real algorithms.

Each trace is an ordered list. A decision is identified by its episode and index. Its accessible history is the preceding prefix. The trace stores the parent BEGIN, open scopes, original observation and tokens, menu, chosen action, policy log probability, concept IDs, original draw index and log probability, pre-action value estimate, next observation and actual reward. The value estimate predicts return and can be inaccurate. Teacher and student never receive task seeds or private simulator state as inputs.

## One-experience protocol

1. Start from the same weights for every trial. Collect until the first failure, trying a fresh task each time with a maximum of 12 attempts. Record the cost of successful draws too. Conditioning on failure changes the training distribution. There is one on-policy update per arm on that same failure.
2. Measure the starting checkpoint on paired composite projects. Use the same projects and random streams after each arm. Keep a separate impossible probe outside solvable accuracy. Restore the checkpoint and start a fresh AdamW optimizer for each arm.
3. All arms use the same recurrent student, action actor-critic objective, measured returns, entropy regularization and one optimizer step. Concept banks and selectors stay frozen. Training replays behavior IDs. A frozen copy of the original projection and recurrent core drives evaluation draws, so changing student features cannot move the selection distribution for an identical history. The transformer and concept architecture are unchanged.
4. Only the teacher sees later evidence. It ranks legal typed proposals with a causal LM next-token distribution. Each proposal includes a decision ID, failure type, evidence references, alternative, applicability condition, confidence and abstention flag. The scope-aware teacher passes the judgments for enclosing scopes down to implementation decisions. This is constrained classification with programmatically attached evidence references and conditions. It does not generate free-form explanations.
5. Validation rejects malformed records, duplicate IDs, invalid evidence, unavailable actions and arbitrary applicability text. Applicability must equal the observed condition at that step. Before limits are visible the only permitted change is to profile. A previously selected profile cannot be replaced using hindsight. This finite grammar limits hindsight leakage in this simulator. It cannot certify the teacher's reasoning or validate arbitrary natural-language conditions.

| Arm | Additional supervision |
| --- | --- |
| A | None |
| B | Indiscriminate. Force an alternative for every substantive choice with a safe alternative. Imitate a profile already taken. |
| C | Selective. Remove scope markers and parent links, classify each decision independently using the observed sequence. |
| D | Selective. Preserve the tree and condition child judgments on the teacher's enclosing-scope findings. |

C and D may preserve correct decisions or abstain for uncertainty or infeasibility. C removes explicit hierarchy from reflection only. The same execution policy and behavior trace are necessary for the paired comparison. Task wording may still suggest hierarchy.

For each target, replay reconstructs the original state from the independent boundary under current weights. Burn-in has no gradients. A differentiable window of 4–16 decisions, shorter near the boundary, stops at the target. Command probabilities normalize summed causal token log likelihoods over the original menu at the configured temperature.

```text
L_retro = -sum_i min(cap, confidence_i) * log pi(alternative_i | original_prefix_i)
L_total = L_actor_critic + retrospective * (L_retro + L_older)
```

The learner accumulates these separate gradients before stepping. Teacher confidence supplies a bounded weight only. No proposal changes rewards or assigns concept IDs. Reusing a Learner keeps a bounded history and replays one older set of targets per update. Each independent trial starts empty so no previous experience can influence one-shot transfer.

## Evaluation and measured results

The [independent audit](../src/reasoner/training/project_evaluation.py) runs after the four updates. It checks which individual constraint would improve if an available decision changed, holding other checks fixed. Several failures can jointly block binary success. A wrong unprofiled plan calls for information, a wrong profiled plan is strategic, and a violated implementation check is tactical. An infeasible budget has no actionable error. A lucky correct plan is preserved. The evaluator's private constraint tables are never sent to the teacher or training loss.

The optional action-tree evaluation sums probabilities across all legal commands on **unseen solvable** projects with budget 9 only. It fixes a concept RNG stream per project, branches only the simulator and recurrent state, and uses the terminal environmental score. This estimates small policy changes with less action-sampling noise. It is exact over commands conditional on that stream. Its evaluation interactions and tokens are logged separately from training. No training project is branched.

### CPU run

Python 3.12.14, torch 2.16.0+cpu, Transformers 5.27.1, pytest 9.2.0. **42 tests passed.** The offline checkpoint test saves and loads a tiny random Transformers model. No pretrained weights were downloaded.

The paired command above used six failures from seven completed draws across three families and two task seeds. Per arm there were 12 solvable probes plus six impossible probes. All arms scored 0/12 before and after. The initial mean action-marginalized success probability was 0.090839. The tiny negative deltas are too small to support a ranking.

| Arm | Targets | Mean change in success probability | Teacher tokens | Student training tokens | Teacher + training seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0 | −3.87e−7 | 0 | 14,761 | 2.83 |
| B | 20 | −4.31e−7 | 66,106 | 14,761 | 3.39 |
| C | 10 | −4.04e−7 | 39,904 | 14,761 | 2.33 |
| D | 9 | −3.86e−7 | 67,490 | 14,761 | 2.76 |

Collection used 58 interactions and 16,296 LM token positions shared by all arms. Each post-update evaluation used 175,809 positions including enumeration. Student counts include padding, repeated prompts, encoder calls and burn-in. Teacher counts are prompt positions used to score next-token labels. Timing excludes initial model loading. Student optimization and environmental budgets are paired. Total teacher computation varies with prompt structure and should be controlled in larger studies.

| Arm | Mistake precision | Recall | Strategy/execution accuracy | Useful alternatives | False revision rate | Brier score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B | .556 | 1.000 | .611 | .444 | .750 | .403 |
| C | .556 | .611 | .250 | .306 | .333 | .224 |
| D | .267 | .417 | .333 | .167 | .583 | .150 |

These are episode means over defined denominators. Type accuracy uses detected strategy and execution errors only (B 6 episodes, C 4, D 3). Precision, useful alternatives and Brier score exclude abstention-only episodes (D 5). Brier measures confidence against whether a proposed action matches an improving alternative. False revision rate uses correct substantive decisions as denominator. No missed-probe errors occurred in these six sources. Separate fixtures exercise all four failure types. On three impossible source tasks, B proposed nine changes, C three and D three. None could fix the underlying budget.

The report also runs 100 held-out projects per family. The public scripted baseline understands simple constraints and assumes single-source semantics in some cases. The oracle can inspect the complete simulator.

| Success rate | Random | Scripted | Oracle |
| --- | ---: | ---: | ---: |
| Processing | 5% | 55% | 100% |
| Algorithms | 6% | 38% | 100% |
| Allocation | 7% | 69% | 100% |

In nine additional sampled trials (task seeds 44–46), all four arms scored 2/18 on the solvable probes both before and after the update. A separate CLI check loaded a random local GPT-2 checkpoint as the shared student and teacher, saved the four updates and reloaded arm D for a new trial.

These controls show that the environment distinguishes policies. The small random-model run offers no evidence of improved learning efficiency. Longer studies need capable frozen teachers, more independent projects and initialization seeds, confidence calibration, and compute-matched controls. Constrained labels, fixed scope structure, synthetic separable checks and conditioning on failures limit generalization.

## Regression benchmark

The [first prototype](prototype.md) documents the underlying architecture and historical runs. The previous CALL test heuristic is now opt-in for the old comparison only. The toy runner and tests remain available.

```bash
PYTHONPATH=src python scripts/smoke.py
PYTHONPATH=src python scripts/compare.py > toy.jsonl
```

Both commands completed on CPU. The smoke run changed bridge and selector parameters. The historical comparison produced 66 records. Neither command tests the new transfer hypothesis.
