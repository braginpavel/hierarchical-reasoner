# Hierarchical concept reasoner

## Conditional memory after one failure

Can a student learn when a correction applies without changing its weights? The [conditional memory report](docs/conditions.md) compares a learned selector to symbolic elimination, a frequency heuristic, two PR #4 weight updates and two oracle diagnostics. See [five worked failures](docs/condition-examples.md) and [machine-readable results](results/conditions).

Run these commands from the repository root in the CPU environment described below. No network access or external checkpoints are needed after dependency installation.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
pytest -q
# Skip the next three commands if the PR #4 checkpoints and coefficient selection exist.
python scripts/foundation.py --modes M1 --split dev --save runs/devweights > runs/dev.jsonl
python scripts/foundation.py --modes M1 --resume runs/devweights --lr .001 \
  --split dev --save runs/repeat > runs/repeat.jsonl
python scripts/adapt.py --weights runs/repeat > runs/selection.jsonl

# Verify paired accuracy on the original three-seed protocol.
python scripts/adapt.py --weights runs/repeat --development runs/selection.jsonl > runs/baseline.jsonl
python scripts/report_pairs.py runs/baseline.jsonl > runs/baseline.json

# Fit three small selectors, freeze, evaluate and bootstrap.
python scripts/fit_conditions.py --weights runs/repeat --out runs/selectors > runs/fit.json
python scripts/study_conditions.py --weights runs/repeat --models runs/selectors \
  --examples runs/examples.jsonl > runs/trials-conditions.jsonl
python scripts/check_condition_oracle.py --weights runs/repeat runs/trials-conditions.jsonl > runs/oracle-audit.json
python scripts/report_conditions.py runs/trials-conditions.jsonl > runs/summary-conditions.json
```

To recompute the published summaries without fitting or evaluating models, run the following from the same environment.

```bash
mkdir -p runs
gzip -dc results/conditions/baseline.jsonl.gz > runs/baseline.jsonl
gzip -dc results/conditions/trials.jsonl.gz > runs/trials-conditions.jsonl
python scripts/report_pairs.py runs/baseline.jsonl
python scripts/report_conditions.py runs/trials-conditions.jsonl
```

The test runner defaults to 200 independent failures per seed. The report needs coverage of all three reserved pairs in the identifiable subset of every seed. For a quick code-path check use `--train 256 --dev 64` for fitting and `--n 5` for evaluation and inspect individual rows. These settings are insufficient for a decision report.

The [simulator](src/reasoner/envs/conditions.py) owns the private trigger. The [memory module](src/reasoner/training/conditions.py) receives only previous public transactions and the failed order. The [training code](src/reasoner/training/condition_fit.py) minimizes subsequent command cross-entropy, while the [study](src/reasoner/training/condition_study.py) keeps M1 and selector weights frozen and updates public evidence alone. R4 and R5 are separate weight-update controls.

## Previous study from PR #4

**Can an agent learn when to apply a correction after one failure?** A small recurrent policy passed the basic competence gate on all three seeds. In 300 independent failures, verified supervision increased the desired action probability by 0.283 on related orders and by 0.279 on matched orders where it was wrong, relative to RL alone. KL preservation helped retention. Both treatments missed the specificity target of 0.03.

Read the [measured research report](docs/context.md), [results](results/context) and [original architecture](docs/prototype.md). Earlier studies are archived in [PR #2](docs/pr2.md) and [PR #3](docs/pr3.md).

## Reproduce on CPU

Use Python 3.11+ in a virtual environment. The measured run used Python 3.12.14, PyTorch 2.16.0+cpu and Transformers 5.27.1. Install dependencies if needed. No model files or network calls are required for these experiments.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
pytest -q
python scripts/foundation.py --modes M1 --seeds 0 --limit 100
```

The last command is a smoke test. All scripts print JSON or JSONL on standard output.

### Reproduce the historical failure

Extract the old files without switching branches. The final command runs four initializations × 100 failures against the original implementation. The optional paired log checks the teacher's citations.

```bash
mkdir -p runs/pr3
git archive 85b981a | tar -x -C runs/pr3
PYTHONPATH=runs/pr3/src python runs/pr3/scripts/transfer.py \
  --workflows --menu-head --temperature 1 --config runs/pr3/configs/diagnostic.toml \
  --schedule runs/pr3/configs/paired.toml --probes 1 --seeds 42 43 44 45 > runs/old.jsonl
PYTHONPATH=runs/pr3/src python scripts/reproduce_v3.py --paired runs/old.jsonl > runs/historical.json
```

### Discrimination, memory and capacity

```bash
python scripts/foundation.py --modes M1 M2 --split dev --save runs/devweights > runs/dev.jsonl
python scripts/foundation.py --modes M1 --resume runs/devweights --lr .001 \
  --split dev --save runs/repeat > runs/repeat.jsonl
python scripts/foundation.py --split test --save runs/weights > runs/foundation.jsonl
python scripts/foundation.py --modes M1 --split test --width 8 > runs/smaller.jsonl
python scripts/foundation.py --modes M1 --split test \
  --ablation head_only body_only no_memory no_retrieval no_aux > runs/ablation.jsonl
python scripts/readback.py --weights runs/weights --adaptation runs/repeat > runs/readback.jsonl
```

The four primary models use the same stream of 10,000 independent orders, random frozen TinyLM, word vocabulary and three initializations. A pass records results at 0, 100, 1,000, 5,000 and 10,000 examples. M1's additional pass restarts AdamW on exactly the same examples. Its example counter is local to that pass. Evaluation does not update weights. Use the default batch size of 12 for the adaptation protocol so the replay stream matches training exactly.

- **M0** uses the recurrent reasoner and cosine menu head.
- **M1** combines the current encoded observation and recurrent soft prefix with candidate embeddings. Candidate states are centered across the menu and projected with their token positions intact.
- **M2** lets each candidate attend to the contextual latent sequence.
- **M3** applies two transformer blocks to the current observation and uses the M1 head. No history is supplied.

The [batched implementation](src/reasoner/training/contextual.py) shares the original block, memory and bridge parameters. For fixed-length controlled orders it uses deterministic top-k routing with held selections. The online project runner retains sampled selections. A regression test compares batched M0 with online replay forced to the same IDs. LM weights, concept banks and selectors remain frozen.

### One-failure adaptation

```bash
python scripts/adapt.py --weights runs/repeat > runs/selection.jsonl
python scripts/adapt.py --weights runs/repeat --development runs/selection.jsonl > runs/trials.jsonl
python scripts/report_context.py --selection runs/selection.jsonl --trials runs/trials.jsonl \
  --foundation runs/foundation.jsonl runs/smaller.jsonl runs/ablation.jsonl > runs/summary.json
```

The runner evaluates competence separately for every initialization and skips any checkpoint that fails. The development run compares preservation weights 0.1, 1 and 10. Only the selected weight enters testing. Use `--n 3` on the second command for a quick check. Each test line contains either the seed's gate or all six treatments on one failed experience. The report resamples sources within each seed. Triples give the paired mean, 2.5th and 97.5th percentiles. Costs distinguish actual frozen-LM positions from subsequent optimization over cached features.

### Recurrent action memory and two-pass review

[Transition framing](src/reasoner/training/transition.py) places the last completed action and reward before the current observation, which already carries public feedback. Replay reconstructs this from prior rows. The raw observation remains separate for command scoring. Pre-fix behavior logs require the historical checkout for exact replay.

Each workflow revision has a basis. Supporting context indexes the pre-action observation at a step. Contradictory evidence indexes the outcome returned by executing that step. A contradiction must disagree with a recorded prediction on a public measurement. Context-only proposals are independently classified and remain unverified.

```bash
python scripts/transfer.py --two-pass --workflows --menu-head --temperature 1 \
  --config configs/diagnostic.toml --schedule configs/paired.toml \
  --probes 1 --seeds 42 --families processing algorithms > runs/two-pass.jsonl
python scripts/report_workflows.py runs/two-pass.jsonl > runs/two-pass.json
```

Omit `--two-pass` for one-way review. The optional second pass summarizes contradictory child evidence for the outer scope and then revisits the children. The flat control gets empty slots and the same calls. The final pass replaces preliminary findings. These scripts use the existing random teacher by default and do not establish a hierarchy advantage.
