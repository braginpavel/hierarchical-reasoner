"""Paired CPU ablations. Equal task opportunities, actual costs recorded separately."""

import argparse
import json
import tomllib
from dataclasses import replace
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from reasoner.agent import Agent
from reasoner.config import Config
from reasoner.envs.toy import RECALL, TASKS, RecallToy, Toy, stop_gap
from reasoner.training.evaluation import drift, metrics
from reasoner.training.lora import LoRAControl
from reasoner.training.rollout import collect
from reasoner.training.trainer import Schedule, Trainer


def experiment(base, variant, seed, steps):
    torch.manual_seed(seed)
    config = {
        "C": replace(base, retrieval="none"),
        "random": replace(base, retrieval="random"),
        "entropy": replace(base, epsilon=0),
        "shuffle": replace(base, shuffle=True),
        "stateless": replace(base, memory=False, retrieval="none"),
        "transient": replace(base, hold=(1,) * base.blocks),
    }.get(variant, base)
    context = {"A": "standard", "B": "text", "LoRA": "standard"}.get(
        variant, "recurrent"
    )
    a = Agent(config, temperature=12.0)
    t = Trainer(
        a,
        {"linear"},
        Schedule(retrospective=0.5 if variant == "E" else 0, bank_interval=2),
        seed,
        toy_baseline=True,
    )
    if variant == "LoRA":
        t = LoRAControl(a, {"linear"})
    ref = [b.bank.weight.clone() for b in a.core.blocks]
    env = Toy()
    interactions = completed = 0
    start = perf_counter()
    revisions = 0
    if variant == "LoRA":
        bootstrap, _ = t.batch(RecallToy(), RECALL, seed, bootstrap=True)
        interactions += sum(len(e.steps) for e in bootstrap)
        completed += len(bootstrap)
    elif context == "recurrent":
        bootstrap = [
            collect(a, RecallToy(), task, seed + j) for j, task in enumerate(RECALL)
        ]
        t.bootstrap(bootstrap)
        interactions += sum(len(e.steps) for e in bootstrap)
        completed += len(bootstrap)
    train_time = perf_counter() - start
    for i in range(steps + 1):
        if i and variant not in ("A", "B"):
            start = perf_counter()
            train, losses = t.batch(env, TASKS[:2], seed + 10 * (i - 1))
            revisions += int("retrospective" in losses)
            train_time += perf_counter() - start
            completed += len(train)
            interactions += sum(len(e.steps) for e in train)
        start = perf_counter()
        held = [
            collect(a, env, task, seed + j, split="heldout", context=context)
            for j, task in enumerate(TASKS[2:])
        ]
        elapsed = perf_counter() - start
        result = metrics(held)
        gaps = [stop_gap(ep, task, env.cost) for ep, task in zip(held, TASKS[2:])]
        retention = [
            collect(
                a, RecallToy(), task, seed + 100 + j, split="probe", context=context
            )
            for j, task in enumerate(RECALL)
        ]
        yield dict(
            seed=seed,
            variant=variant,
            round=i,
            retrospective_updates=revisions,
            completed=completed,
            train_interactions=interactions,
            train_seconds=train_time,
            eval_seconds=elapsed,
            retention=metrics(retention)["score"],
            drift=drift(a, ref),
            stop_gap=mean(g for g in gaps if g is not None)
            if any(g is not None for g in gaps)
            else None,
            **result,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    base = Config(
        **tomllib.loads(
            (Path(__file__).resolve().parents[1] / "configs/tiny.toml").read_text()
        )
    )
    for seed in args.seeds:
        for variant in [
            "A",
            "B",
            "C",
            "D",
            "E",
            "random",
            "entropy",
            "shuffle",
            "stateless",
            "transient",
            "LoRA",
        ]:
            for result in experiment(base, variant, seed, args.steps):
                print(json.dumps(result), flush=True)
