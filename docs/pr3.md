> Historical study at commit 85b981a. Run the commands in that checkout to reproduce the measurements. Current recurrent inputs and evidence validation have changed. See the [current study](../README.md).

# Hierarchical concept reasoner

Can an agent learn a transferable lesson from one failure without trying a repair on the original project? This repository separates learning a verified correction, generalizing it to new decisions, and finding useful corrections through hierarchical reflection.

**CPU result** — The diagnostic action head learned the supplied correction on 100/100 failed orders. It also favored that action on unrelated orders where it was wrong. The random frozen teacher made the same proposals with flat, hierarchical and shuffled feedback. **These results do not establish transferable reasoning.** See the [research report](one-shot.md) and [machine-readable results](../results).

The recurrent transformer, memory, concept banks and original decoder are unchanged. The [prototype](prototype.md) documents the architecture. The [PR #2 study](pr2.md) describes the earlier simulator. Both remain available for regression tests.

## Reproduce on CPU

Run from the repository root in a Python 3.11+ virtual environment. The measured run used Python 3.12.14, PyTorch 2.16.0+cpu and Transformers 5.27.1. Install the appropriate PyTorch wheel for your platform. After installation all commands run offline.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs
pytest -q
```

### 1. Can the student learn a known correction?

```bash
python scripts/corrections.py --develop > runs/development.jsonl
python scripts/inspect_decoder.py > runs/length.json
python scripts/corrections.py > runs/decoder.jsonl
python scripts/corrections.py --config runs/development.jsonl > runs/controlled.jsonl
python scripts/report_corrections.py runs/decoder.jsonl > runs/decoder.json
python scripts/report_corrections.py runs/controlled.jsonl > runs/corrections.json
```

Use `--n 3` on either test run for a smoke test. Use `--config results/development.jsonl` to skip development and use the recorded selection. The two test runs each use 100 **failed** four-interaction orders, a fixed initial model and one three-way decision. Unchanged prefixes and 20 new probes are scored after every step. The deterministic [diagnostic rules](../src/reasoner/envs/fixtures.py) see the public order, menu and failed submission. They have no role in the workflow comparison.

Each raw JSON line contains one source and all five arms, per-step probabilities, gradients, update norms, costs and the number of successful draws skipped. The shared R0 measurement is the pre-update baseline. In the reports, triples are estimate, lower and upper 95% bootstrap limits. Probabilities are on a 0–1 scale. A win means a strictly positive left-minus-right difference, including for fields where lower is preferable.

### 2. Does the benchmark require memory and strategy-dependent execution?

```bash
python scripts/validate_workflows.py > runs/workflows.json
```

[Workflows](../src/reasoner/envs/workflow.py) are deterministic seeded simulations with 13–32 interactions, six or more choices, nested scopes and delayed settlement. A profile consumes a tick and costs 0.04 reward. Recovery consumes a tick and costs 0.02. A bit in the initial notice affects layout later. Extra interactions require ordered buffer or lease handoffs. The student and teacher receive only public information. The simulator has no shell or file interface.

| Family | Plans | Interaction across levels | Held-out structure |
| --- | --- | --- | --- |
| Processing | batch, streaming, partition | Buffer width changes memory and boundary handling. Partitions require merging. | Two inputs with separate record boundaries and shared space |
| Algorithms | pairwise, indexing, hashing | Ordering, multiplicities and pages affect feasibility and counting. | Cross-run matching, including unique runs needing match tracking |
| Allocation | sequential, parallel, staged | Dispatch and reservation affect a later worker withdrawal and restart cost. | Two branches with a join that needs a reserved team |

The [audit](../src/reasoner/training/workflow_audit.py) separately computes attainable success and reward after costs over compatible worlds. Its conclusions never feed a training target. See the [validation and attribution methods](one-shot.md#benchmark-validation).

### 3. Does hierarchical reflection improve the proposals?

```bash
python scripts/transfer.py --workflows --menu-head --temperature 1 \
  --config configs/diagnostic.toml --schedule configs/paired.toml \
  --probes 1 --seeds 42 43 44 45 --log runs/observed.jsonl > runs/paired.jsonl
python scripts/report_workflows.py runs/paired.jsonl > runs/hierarchy.json
```

The observation log appends one public training trajectory per failure. Use a fresh path for each run. Each study line includes the source ID, seed, arm, proposals, before/after probability, resource use and a post-training audit. The script rejects unmatched budgets. Use `--budget 16` or `--budget 20` for longer projects. Long transcripts require a teacher context that fits them in full. Omit `--menu-head` for the original decoder. Omit `--workflows` for the PR #2 experiment.

### Historical reproduction

Use the old source to reproduce the original grading and teacher prompts. This extracts committed files into a separate directory and leaves the working tree in place.

```bash
mkdir -p runs/pr2
git archive ea08219 | tar -x -C runs/pr2
PYTHONPATH=runs/pr2/src python scripts/reproduce_v2.py > runs/reproduction.json
PYTHONPATH=runs/pr2/src python runs/pr2/scripts/transfer.py \
  --seeds 42 43 --probes 2 --enumerate-paths > runs/legacy.jsonl
PYTHONPATH=runs/pr2/src python runs/pr2/scripts/report_transfer.py runs/legacy.jsonl > runs/legacy.json
```

## Local pretrained models

Start with a small local causal Transformers checkpoint that has an EOS token, supports input embeddings and hidden states, and encodes the teacher's option letters as distinct single tokens. The teacher must accommodate the full transcript. Use a suitable CUDA build of PyTorch and install the GPU extras in that environment.

```bash
python -m pip install -e '.[gpu]'
export PYTHONPATH=src
python scripts/transfer.py --workflows --menu-head --temperature 1 \
  --config configs/diagnostic.toml --schedule configs/paired.toml \
  --device cuda:0 --quantized --lm /local/student \
  --probes 1 --seeds 42 --families processing algorithms > runs/local.jsonl
python scripts/report_workflows.py runs/local.jsonl
```

This shares one frozen 4-bit LM. Add `--teacher /local/teacher` for a separate, unquantized frozen teacher if memory allows. Omit `--quantized` for full precision. Local loading uses `local_files_only=True`. A compatible `--checkpoint` can initialize the reasoner and bridge. The menu head is randomly initialized unless included in that checkpoint. The workflow runner restores each arm from the same weights and uses fresh AdamW state. It discards each update after evaluation. Updates never accumulate across sources.

A tiny locally saved random Transformers model exercised the shared-model path on CPU. **No pretrained or GPU results are reported.** Fit on 24–32 GB is unverified. Long transcripts, attention, full-vocabulary logits and exact enumeration can dominate cost. Check memory on the short run before increasing the number of probes or projects. Reserve new seeds for a confirmatory evaluation and repeat across independently initialized checkpoints.
