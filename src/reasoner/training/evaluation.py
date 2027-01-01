from collections import Counter, defaultdict
from itertools import combinations
from math import exp, log
from statistics import mean

import torch

from .rollout import collect


def metrics(episodes):
    usage = defaultdict(Counter)
    pairs = Counter()
    entropy = []
    behaviors = defaultdict(Counter)
    costs = []
    stops = []
    for ep in episodes:
        costs.append(sum(s.info["cost"] for s in ep.steps))
        for row in ep.steps:
            cmd = row.menu[row.action]
            if cmd.startswith("STOP"):
                stops.append(row.info["remaining"])
            for i, h in enumerate(row.concepts):
                if not h:
                    continue
                for index in h["ids"]:
                    behaviors[f"{i}/{index}"][cmd] += 1
                if h["logp"] is not None:
                    entropy.append(h["entropy"])
                    usage[i].update(h["ids"])
                    pairs.update(
                        f"{i}/{a}/{b}" for a, b in combinations(sorted(h["ids"]), 2)
                    )

    def perplexity(counter):
        return exp(
            -sum(
                (v / counter.total()) * log(v / counter.total())
                for v in counter.values()
            )
        )

    return {
        "score": mean(e.steps[-1].info["score"] for e in episodes),
        "cost": mean(costs),
        "reward": mean(sum(s.reward for s in e.steps) for e in episodes),
        "stop_rate": len(stops) / len(episodes),
        "interactions": sum(len(e.steps) for e in episodes),
        "usage": dict(usage),
        "co_selection": pairs,
        "action_entropy": mean(
            row.action_entropy for ep in episodes for row in ep.steps
        ),
        "entropy": mean(entropy) if entropy else 0.0,
        "effective_vocab": {i: perplexity(u) for i, u in usage.items()},
        "behavior_diversity": {k: perplexity(v) for k, v in behaviors.items()},
    }


def evaluate(trainer, env, tasks, seeds, context="recurrent"):
    if trainer.families.intersection(t.family for t in tasks):
        raise ValueError("training family in evaluation")
    return {
        seed: metrics(
            [
                collect(trainer.agent, env, t, seed, split="heldout", context=context)
                for t in tasks
            ]
        )
        for seed in seeds
    }


def drift(agent, reference):
    return [
        float(
            1
            - torch.nn.functional.cosine_similarity(
                b.bank.weight.double(), old.double()
            ).mean()
        )
        for b, old in zip(agent.core.blocks, reference)
    ]
