"""Isolate single-target learning from the main teacher and benchmark."""

import random
from dataclasses import asdict, dataclass, replace
from statistics import mean

import torch
from torch.nn.functional import cosine_similarity

from ..agent import Agent
from ..config import Config
from ..envs.fixtures import FAMILIES, KINDS, Fixture, Order, public_correction
from .action_head import MenuHead
from .experiment import Cost
from .replay import replay
from .rollout import collect
from .single_failure import freeze_concepts
from .transition import recurrent_input


@dataclass(frozen=True)
class Setting:
    lr: float = 0.0003
    coefficient: float = 0.5
    temperature: float = 12
    steps: int = 1
    head: str = "decoder"
    clip: float = 1.0
    critic: float = 0.5


def model(s):
    torch.manual_seed(0)
    a = Agent(
        Config(
            width=16,
            heads=2,
            blocks=2,
            iterations=2,
            slots=6,
            prefix=3,
            concepts=8,
            picks=2,
            hold=(4, 1),
        ),
        temperature=s.temperature,
    )
    if s.head == "menu":
        a.menu_head = MenuHead(a.bridge, 16)
    freeze_concepts(a)
    return a.eval()


def source(a, i, seed):
    rng = random.Random(seed)
    for attempt in range(100):
        task = Order(
            seed * 100 + attempt, FAMILIES[i % 3], KINDS[(i // 3) % 3], rng.randrange(3)
        )
        ep = collect(a, Fixture(), task, task.seed)
        if ep.steps[-1].reward < 0:
            row = ep.steps[1]
            correct = public_correction(row.observed, row.menu, ep.steps[-1].actual)
            (wrong,) = set(range(3)) - {correct, row.action}
            return ep, task, correct, wrong, attempt
    raise RuntimeError("no failed fixture")


@torch.no_grad()
def probe_set(a, task, correct, count):
    rng = torch.Generator().manual_seed(task.seed + 900000)
    first = a.bridge.tokens(Fixture().reset(task.seed, task).text())
    start = a.core.start()
    init, _ = a.advance(first, start, [-1], rng)

    def selections(u):
        return {k: d.ids.tolist() for k, d in u.draws.items()}

    probes = []
    for j in range(2 * count):
        related = j < count
        target = correct if related else (correct + 1 + j % 2) % 3
        order = replace(
            task,
            seed=10**10 + task.seed * 100 + j,
            style="related" if related else "control",
            requirement=target,
        )
        obs, menu = order.card()
        tokens = a.bridge.tokens(obs.text())
        u, _ = a.advance(
            recurrent_input(a.bridge, tokens, "BEGIN work", 0.0),
            init.state,
            [-1, 0],
            rng,
        )
        probes.append((tokens, menu, selections(u), target))
    return first, selections(init), probes


def context(a, ep):
    row, u, prefix = list(replay(a, ep, 0, 2))[-1]
    return (
        a.policy(row.observation, row.menu, prefix),
        a.value(u.latent.mean(0)).squeeze(),
        prefix,
    )


@torch.no_grad()
def measure(a, ep, probes, target):
    lp, _, _ = context(a, ep)
    first, ids, items = probes
    init, _ = a.advance(first, a.core.start(), [-1], forced=ids)
    probs = []
    for tokens, menu, forced, _ in items:
        _, p = a.advance(
            recurrent_input(a.bridge, tokens, "BEGIN work", 0.0),
            init.state,
            [-1, 0],
            forced=forced,
        )
        probs.append(a.policy(tokens, menu, p).exp().tolist())
    n = len(items) // 2
    return {
        "logp": lp.tolist(),
        "p": lp.exp().tolist(),
        "related": [r[target] for r in probs[:n]],
        "control_same": [r[target] for r in probs[n:]],
        "control_correct": [
            r[item[3]] for r, item in zip(probs[n:], items[n:], strict=True)
        ],
    }


def norms(named, values):
    groups = {}
    for (name, _), v in zip(named, values, strict=True):
        key = ".".join(name.split(".")[:-1])
        groups[key] = groups.get(key, 0.0) + float(v.square().sum())
    return {k: v**0.5 for k, v in groups.items()}


def flat(values):
    return torch.cat([x.flatten() for x in values])


def cosine(x, y):
    return float(cosine_similarity(x, y, dim=0))


def diagnose(a, ep, correct, wrong, named, s):
    lp, v, prefix = context(a, ep)
    row = ep.steps[1]
    assert abs(lp[row.action].item() - row.logp) < 1e-4
    advantage = ep.steps[-1].reward * 0.99**2 - v
    actor = -lp[row.action] * advantage.detach() + 0.01 * (lp.exp() * lp).sum()
    critic = s.critic * advantage.square()
    losses = {
        "actor": actor,
        "critic": critic,
        "rl": actor + critic,
        "retro": -lp[correct] * 0.8 * s.coefficient,
        "wrong": -lp[wrong] * 0.8 * s.coefficient,
    }
    metrics = {}
    gradients = {}
    for k, obj in losses.items():
        g = torch.autograd.grad(
            obj, [w for _, w in named], allow_unused=True, retain_graph=True
        )
        values = [
            x if x is not None else torch.zeros_like(w)
            for x, (_, w) in zip(g, named, strict=True)
        ]
        gradients[k] = flat(values)
        metrics[k] = {
            "norm": float(gradients[k].norm()),
            "modules": norms(named, values),
        }
    metrics["rl_retro_cos"] = cosine(gradients["rl"], gradients["retro"])
    metrics["prefix_grad"] = float(torch.autograd.grad(lp[correct], prefix)[0].norm())
    with torch.no_grad():
        zero = a.policy(row.observation, row.menu, torch.zeros_like(prefix))
        metrics["prefix_zero_tv"] = float(0.5 * (lp.exp() - zero.exp()).abs().sum())
        metrics["lengths"] = [len(a.bridge.tokens(x)) for x in row.menu]
    return metrics


def optimize(a, ep, target, arm, s, named, callback=None):
    params = [p for _, p in named]
    opt = torch.optim.AdamW(params, lr=s.lr)
    row = ep.steps[1]
    trace = []
    for j in range(s.steps):
        start = [w.detach().clone() for w in params]
        opt.zero_grad(set_to_none=True)
        lp, v, _ = context(a, ep)
        if not j:
            if abs(lp[row.action].item() - row.logp) > 1e-4:
                raise ValueError("behavior mismatch")
            ret = ep.steps[-1].reward * 0.99**2
            adv = ret - v.detach()
        ratio = (lp[row.action] - row.logp).exp()
        rl = (
            -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2))
            + s.critic * (ret - v).square()
            + 0.01 * (lp.exp() * lp).sum()
        )
        retro = -0.8 * s.coefficient * lp[target]
        loss = {"R1": rl, "R2": rl + retro, "R3": rl + retro, "R4": retro}[arm]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, s.clip, error_if_nonfinite=True)
        opt.step()
        trace.append(
            {
                "loss": float(loss.detach()),
                "norm": float(norm),
                "clip_factor": min(1.0, s.clip / (float(norm) + 1e-6)),
                "gradient_modules": norms(
                    named,
                    [
                        v.grad if v.grad is not None else torch.zeros_like(v)
                        for v in params
                    ],
                ),
                "step_update": norms(
                    named, [w.detach() - b for w, b in zip(params, start, strict=True)]
                ),
            }
        )
        if callback and j + 1 < s.steps:
            trace[-1]["measurement"] = callback()
    return trace


def run(s, i, seed, probes=10, dev=False):
    a = model(s)
    named = [(k, v) for k, v in a.named_parameters() if v.requires_grad]
    initial = [v.detach().clone() for _, v in named]
    with Cost(a) as shared:
        ep, task, target, wrong, excluded = source(a, i, seed)
        samples = probe_set(a, task, target, probes)
        before = measure(a, ep, samples, target)
        gradients = diagnose(a, ep, target, wrong, named, s)
    result = {
        "setting": asdict(s),
        "seed": seed,
        "family": task.family,
        "kind": task.kind,
        "task": task.id,
        "excluded_successes": excluded,
        "interactions": (excluded + 1) * 4,
        "original": ep.steps[1].action,
        "menu": ep.steps[1].menu,
        "correct": target,
        "wrong": wrong,
        "teacher_tokens": 0,
        "shared_tokens": shared.tokens,
        "shared_seconds": shared.seconds,
        "diagnostics": gradients,
        "R0": {
            "measurement": before,
            "steps": [],
            "train_tokens": 0,
            "eval_tokens": 0,
            "update_norm": 0.0,
        },
    }
    updates = {}
    for arm in ["R1", "R2"] if dev else ["R1", "R2", "R3", "R4"]:
        with torch.no_grad():
            for (_, v), orig in zip(named, initial, strict=True):
                v.copy_(orig)
        mid = []

        def evaluate_step(mid=mid):
            with Cost(a) as timing:
                measured = measure(a, ep, samples, target)
            mid.append(timing)
            return measured

        with Cost(a) as train:
            trace = optimize(
                a,
                ep,
                wrong if arm == "R3" else target,
                arm,
                s,
                named,
                None if dev else evaluate_step,
            )
        for t in mid:
            train.tokens -= t.tokens
            train.seconds -= t.seconds
        with Cost(a) as evaluation:
            m = measure(a, ep, samples, target)
        for t in mid:
            evaluation.tokens += t.tokens
            evaluation.seconds += t.seconds
        differences = [
            w.detach() - orig for (_, w), orig in zip(named, initial, strict=True)
        ]
        updates[arm] = flat(differences)
        result[arm] = {
            "measurement": m,
            "steps": trace,
            "module_updates": norms(named, differences),
            "update_norm": float(updates[arm].norm()),
            "train_tokens": train.tokens,
            "eval_tokens": evaluation.tokens,
            "train_seconds": train.seconds,
            "eval_seconds": evaluation.seconds,
        }
    result["r1_r2_update_cos"] = cosine(updates["R1"], updates["R2"])
    if not dev:
        result["r2_r3_update_cos"] = cosine(updates["R2"], updates["R3"])
    return result


def outcomes(record, arm):
    m = record[arm]["measurement"]
    return {
        "source": m["p"][record["correct"]],
        "logp": m["logp"][record["correct"]],
        "original": m["p"][record["original"]],
        "other": m["p"][record["wrong"]],
        "related": mean(m["related"]),
        "control_same": mean(m["control_same"]),
        "control_correct": mean(m["control_correct"]),
        "specificity": mean(m["related"]) - mean(m["control_same"]),
    }
