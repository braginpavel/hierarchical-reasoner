"""Run exclusively with PYTHONPATH pointing at the unmodified PR #3 checkout."""

import argparse
import json
from dataclasses import replace
from statistics import mean
from unittest.mock import patch

import torch

from reasoner.envs.workflow import Job, Workflow
from reasoner.training.control import Setting, context, model, optimize, source
from reasoner.training.replay import replay
from reasoner.training.rollout import collect


@torch.no_grad()
def score(agent, episode, task):
    row = episode.steps[1]
    result = []
    for requirement in range(3):
        obs, menu = replace(task, requirement=requirement).card()
        assert menu == row.menu
        copy = replace(
            episode,
            steps=[
                episode.steps[0],
                replace(row, observation=agent.bridge.tokens(obs.text())),
            ],
        )
        result.append(context(agent, copy)[0].exp())
    return torch.stack(result)


def historical(seed, n):
    s = Setting(head="menu", lr=0.001, coefficient=2, temperature=1, steps=4)
    torch.manual_seed(seed)
    # The historical factory sets the seed internally to zero.
    with patch("torch.manual_seed", return_value=None):
        a = model(s)
    named = [(k, p) for k, p in a.named_parameters() if p.requires_grad]
    start = [p.detach().clone() for _, p in named]

    def restore():
        with torch.no_grad():
            for (_, p), v in zip(named, start, strict=True):
                p.copy_(v)

    local, other = [], []
    same = [0, 0]
    for i in range(n):
        restore()
        ep, task, correct, _, _ = source(a, i, 20000 + i)
        baseline = score(a, ep, task)
        same[0] += int(baseline.argmax(1).unique().numel() == 1)
        for arm in ("R1", "R2"):
            restore()
            optimize(a, ep, correct, arm, s, named)
            if arm == "R1":
                rl = score(a, ep, task)
            else:
                retro = score(a, ep, task)
        same[1] += int(retro.argmax(1).unique().numel() == 1)
        delta = (retro - rl)[:, correct].tolist()
        local.append(delta.pop(correct))
        other.extend(delta)
    return {
        "seed": seed,
        "n": n,
        "source": mean(local),
        "counterfactual": mean(other),
        "positive": sum(x > 0 for x in other),
        "same_before": same[0],
        "same_after": same[1],
    }


@torch.no_grad()
def memory():
    a = model(Setting(head="menu", temperature=1))
    e = collect(a, Workflow(), Job("processing", 7), 7)

    def recovery(j):
        r = e.steps[6]
        r.action = j
        r.tokens = a.bridge.tokens(r.menu[j])
        row, u, p = list(replay(a, e, 0, 10))[-1]
        return u.latent, a.policy(row.observation, row.menu, p).exp()

    return [torch.equal(x, y) for x, y in zip(recovery(0), recovery(1), strict=True)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--paired")
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = [historical(seed, args.n) for seed in range(4)]
    result = {"runs": rows, "same_latent_and_recovery": memory()}
    for key in ["source", "counterfactual", "positive", "same_before", "same_after"]:
        result[key] = (mean if key in ("source", "counterfactual") else sum)(
            r[key] for r in rows
        )
    if args.paired:
        with open(args.paired) as f:
            proposals = [
                r
                for row in map(json.loads, f)
                if row["arm"] == "D"
                for r in row["revisions"]
                if not r["abstain"]
            ]
        result["corrections"] = len(proposals)
        result["earlier_only"] = sum(
            max(r["evidence"]) < r["decision_id"] for r in proposals
        )
    print(json.dumps(result, indent=2))
