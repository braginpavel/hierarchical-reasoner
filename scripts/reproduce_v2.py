"""Run against the PR #2 checkout to retain historical logging and attribution."""

import json
import re
from types import SimpleNamespace

import torch

from reasoner.agent import Agent
from reasoner.config import Config
from reasoner.envs.projects import FAMILIES, PROBE, Project, Projects
from reasoner.envs.protocol import Action
from reasoner.training.project_evaluation import mistakes, scripted
from reasoner.training.replay import replay
from reasoner.training.rollout import collect
from reasoner.training.single_failure import Learner, Target


def memoryless(obs, menu):
    if len(menu) == 1:
        return menu[0]
    t = obs.output
    if "target_rows=" in t:
        values = list(map(int, re.findall(r"\d+", t)))
        return menu[int(sum(values[:-2]) != values[-1])]
    if "expected_matches=" in t:
        a, b, goal = map(int, re.findall(r"\d+", t))
        return menu[[1, a * b, min(a, b)].index(goal)]
    if "due=" in t:
        a, b, c, d = map(int, re.findall(r"\d+", t))
        return menu[int(a + b + c <= d)]
    return scripted(obs, menu)


def run():
    env = Projects()
    total = changed = 0
    history = {}
    for family in FAMILIES:
        for i in range(2000):
            t = Project(family, i, True, (9, 16, 24, 32)[i % 4])
            obs = env.reset(i, t)
            while True:
                menu = env.commands()
                cmd = memoryless(obs, menu)
                if PROBE in menu:
                    row = SimpleNamespace(menu=menu, action=0, decision_id=1)
                    history.setdefault(obs.text(), set()).add(
                        bool(mistakes(t, SimpleNamespace(steps=[row])))
                    )
                obs, _, done, info = env.step(Action.parse(cmd))
                if done:
                    total += info["score"]
                    break
            if i < 200:
                tables = []
                for name in env.work.strategies:
                    env.reset(i, t)
                    env.step(Action.parse(env.commands()[0]))
                    env.step(Action("CHOOSE", name))
                    tables.append([c.valid for c in env.work.checks])
                changed += tables[0] != tables[1]
    torch.manual_seed(0)
    a = Agent(
        Config(
            width=16,
            heads=2,
            blocks=2,
            slots=6,
            chunk=32,
            iterations=2,
            prefix=3,
            concepts=8,
            picks=2,
            hold=(4, 1),
        ),
        temperature=12.0,
    )
    traces = [collect(a, Projects(), Project("processing", i), i) for i in range(8)]
    rows = [r for e in traces for r in e.steps][:50]
    for e in traces:
        row = e.steps[2]
        if len(row.menu) != 2 or not mistakes(Project("processing", e.seed), e).get(2):
            continue

        def probability(e=e, row=row):
            with torch.no_grad():
                p = list(replay(a, e, 0, 3))[-1][2]
                return float(
                    a.policy(row.observation, row.menu, p).exp()[1 - row.action]
                )

        before = probability()
        l = Learner(a, "D")
        l.backward(e, {2: Target(row.menu[1 - row.action], 0.8)}, True)
        torch.nn.utils.clip_grad_norm_(l.fast, 1.0)
        l.opt.step()
        return {
            "memoryless_success": total,
            "changed_checks": changed,
            "conflicting_public_cases": sum(len(x) > 1 for x in history.values()),
            "empty_assumptions": sum(not r.assumptions for r in rows),
            "scalar_predictions": sum(
                r.expected.startswith("expected return") for r in rows
            ),
            "seed": e.seed,
            "before": before,
            "after": probability(),
        }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(run()))
