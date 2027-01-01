> Historical prototype and regression benchmark from PR #1. See the [current study](../README.md) for the new protocol. The old diagnostic rule now requires explicit opt-in. The original measurements below predate that change.

# Hierarchical concept reasoner

An executable single-stream PyTorch prototype for testing learning per completed experience. One frozen causal LM encodes observations, supplies full-history teacher decisions and scores the student's textual commands. The CPU examples use random weights. **No improvement in reasoning has been demonstrated.**

## Run on CPU

Use Python 3.11+ in a clean virtual environment. Install the CPU wheel appropriate for your platform. On Linux the following commands work with pip.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test]'
pytest -q
PYTHONPATH=src python scripts/smoke.py --log /tmp/verified.jsonl
PYTHONPATH=src python scripts/compare.py > /tmp/compare
```

Tests and scripts use local resources after installation. No model downloads, credentials or GPUs are needed. The smoke script takes `--seed`, `--steps`, `--temperature`, `--config` (TOML fields of `Config`) and `--schedule` (TOML fields of `Schedule`). The log is append-only. It contains the on-policy episodes, including potentially sensitive observations, and should stay out of version control.

`Config()` uses four pre-norm blocks, width 512, eight heads, 4x FFNs, 900 slots, 100-vector chunks, 4096 rows per bank, five draws, one iteration and 16 prefix tokens. Use `slots=256` for lighter runs. `configs/tiny.toml` is much smaller. To use a local Transformers checkpoint with compatible causal LM, embedding and EOS interfaces:

```python
from reasoner.agent import Agent
from reasoner.config import Config
from reasoner.llm_bridge import pretrained
from reasoner.training.trainer import Trainer

lm, tokenizer = pretrained("/path/to/local/checkpoint")
agent = Agent(Config(), lm, tokenizer)
trainer = Trainer(agent, train_families={"linear"})
```

The optional `gpu` extra supports `pretrained(path, quantized=True)` on CUDA device 0. Put the trainable modules on the same device before constructing the optimizer. Large-model placement, 4-bit compatibility, throughput and memory requirements remain unverified.

## Decisions and learning

1. The bridge encodes consecutive chunks independently with causal positions. A trainable projection outside the no-grad encoder feeds the recurrent core. Each block queries the current observation representation and identified slots. The first chunk determines the choices for this interaction. Later chunks and shared iterations reuse them. Learned gates write back after each iteration. Only the slots and selection metadata persist.
2. Each ordered draw mixes masked softmax with uniform exploration over remaining IDs. The trace stores the sum of conditional log probabilities and entropies along the sampled path. Selected embeddings enter attention as transient keys and values. Block zero binds to the root, deeper blocks to the corresponding open depth or deepest available scope. A binding change or interval expiry triggers a fresh draw. Defaults hold for 8, 4, 2 and 1 interactions. Scope identifiers are BEGIN decision indices, with -1 for the root.
3. Learned queries read the final latent state into a soft prefix. The decoder sees this prefix and the complete current observation. It scores each legal command including EOS with shifted causal token likelihoods, divides the sum by temperature and normalizes over the menu. This distribution defines both sampling and policy replay. Separate generators drive commands and selections. Teacher forcing masks right padding. Frozen decoder weights still transmit gradients to the prefix.
4. Bootstrap uses token CE against the frozen teacher's highest-scoring legal command given the recorded history through this observation. Recall tasks remove the initial specification before the WRITE decision. The student gets no history string. The mock teacher has no special expertise.
5. The trainer collects a whole batch before updating. It reconstructs the joint policy once, checks versions and behavior probabilities, then uses Monte Carlo action returns and a pre-selection critic for each new draw. A held selection receives discounted rewards through its duration plus detached continuation value at the next draw. These terms differentiate factors of one joint policy. A held ID contributes no new policy term. Entropy is regularized. No stale PPO or success-based embedding labels are used.
6. A separate head predicts the next observed output's token distribution. A deterministic reflector inspects each completed training rollout. After an unsuccessful early submission or STOP following a write, it can suggest an available public test if time permits. Revisions carry evidence indices, applicability and uncertainty. They remain unverified. Separate bounded queues feed prediction and capped confidence-weighted revision CE. Replay forces original IDs, burns in under current weights without gradients and differentiates a 4–16 decision window, shorter at boundaries.
7. Banks start frozen. On a slower schedule only bank weights train against teacher CE. IDs retain their row indices. No automatic reinitialization occurs. Checkpoints include model and bank versions, settings and optimizer states. JSONL records independent boundaries, scopes, actions, prior THINK notes, predicted tokens or PREDICT claims, actual outcomes, costs and optional detached snapshots. Replay always rebuilds from the boundary. The snapshots are diagnostic for now.

## Task boundary

`envs/protocol.py` defines the action grammar and reset, menu and step interface. Trusted domain callbacks can adapt software, optimization or ML evaluators. Tasks supply id, family and budget. Steps report cost, remaining budget and score. Only observations and legal commands reach the policy.

`Toy` evaluates bounded integer programs using inc, double, neg and square. Programs have at most eight operations and bounded intermediate values. The evaluator generates six hidden inputs in memory. CALL test uses a public example. Only SUBMIT earns test credit. Each action costs 0.02 by default. STOP saves future costs and receives no bonus. The evaluation-only STOP gap enumerates feasible submissions from the same prefix and deducts additional costs. This is an oracle opportunity gap, not an estimate of the learned continuation policy.

The runner has no shell, file, network, dynamic evaluation or arbitrary Python interface. Isolation is by the restricted language within the evaluator process. Never pass untrusted Python callbacks. Full Bash/Python and external domain backends are unimplemented. They would require a separate resource-limited container without host mounts, credentials or network, with hidden tests outside it.

## CPU verification and evaluation

The commands above ran with Python 3.12.14, torch 2.16.0+cpu, Transformers 5.27.1 and pytest 9.2.0. All **24 tests passed**, including a local randomly initialized GPT-2, deterministic sampling, causal masking, scope replay, current-weight burn-in, gradient isolation, LoRA and runner bounds.

The two-update smoke run used one-hot bank rows to make individual IDs identifiable. Bridge output weight change was 0.02250 in L2 norm and the first selector's weight change was 0.00620. The slow bank step ran. Held-out scores were zero.

The comparison script emits JSONL before training rounds and after each round, following bootstrap for trainable variants. A uses the current observation, B textual history, C recurrence alone, D recurrence with concepts and E adds retrospective updates. Other controls use random retrieval, pure softmax with entropy regularization, shuffled slots, stateless processing, one-step holds and rank-four feed-forward LoRA on the tiny LM. Models share the same initial LM per seed. The trainer restricts training to the linear family. Composition and the infeasible quadratic task are held out. The recall retention probe uses the training family separately.

| Seed | Final held-out score, all 11 variants | Mean evaluation cost | Train interactions per trainable variant | E revision updates | Mean gap at STOP |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 0 | 0.04 | 14 | 2 | 0.47 |
| 43 | 0 | 0.08 | 19 | 0 | no STOP |

The run produced 66 records across two seeds and three checkpoints. Each trainable variant completed six training experiences including bootstrap. A and B have no training updates. Final recall scores were also zero. The logs include elapsed time, cost, interactions, entropy, usage, effective vocabulary, co-selection, per-ID command diversity and cosine drift. Association between a command and an ID does not establish semantic meaning or causality.

## Open research and engineering issues

- The legal menu limits generation and summed sequence scores favor short commands. The decoder and teacher require their entire prompts to fit the LM context. Encoder chunking does not remove that limit. The current implementation repeats prompts per candidate and retains the full on-policy graph. Long episodes and 4–8B models need memory profiling and batching work.
- The prototype treats each reset as an independent stream. Continuing across dependent tasks, restoring replay queues and RNG state, accelerating burn-in with validated snapshots, and distributed logging remain open.
- The factual head predicts token frequencies without conditioning on a chosen action. The rule-based reflector has one diagnostic strategy. There is no learned reflector, counterfactual verification, alternative-ID supervision, clustering pipeline or behavioral concept evaluator. Drift and diversity are proxies.
- Task budgets and seeds are paired. Compute, training time and token costs are not equalized. LoRA uses a previous-batch baseline and only the tiny LM's feed-forward layers. A cost-matched pretrained study with more seeds, independent repositories, richer held-out tasks and calibrated continuation values remains necessary. The tiny smoke and comparison runs cannot establish the research hypothesis.
