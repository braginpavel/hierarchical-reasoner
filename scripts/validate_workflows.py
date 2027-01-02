"""CPU-only environment validation. Scripted policies see only public inputs."""

import ast
import json
import random
import re
from statistics import mean

from reasoner.envs.projects import FAMILIES, PROBE
from reasoner.envs.protocol import Action
from reasoner.envs.workflow import (
    PLANS,
    Job,
    Spec,
    Workflow,
    generate,
    layout,
    operation,
    phase,
    simulate,
)
from reasoner.training.workflow_audit import optimum


def scripted(obs, menu, history):
    if len(menu) == 1 or PROBE in menu:
        return 0
    family = FAMILIES.index(obs.goal)
    text = obs.output
    if text.startswith("nominal"):
        pairs = re.findall(r"\((\d+), (\d+)\)", text)
        m, t = map(int, pairs[-1])
        return next(
            (
                i
                for i, (peak, time) in enumerate(pairs[:3])
                if int(peak) <= m and int(time) + 1 <= t
            ),
            0,
        )
    if history:
        initial = history[0][0].output
        sizes = ast.literal_eval(initial.split("parts=")[1].split(")")[0] + ")")
        bit, dup = map(int, re.findall(r"=(\d)", initial)[:2])
        spec = Spec(family, sizes, bit, dup, False, 0.0, 0)
        plan = history[2][1]
    else:
        spec = Spec(family, (21,), 0, 0, False, 0.0, 0)
        plan = PLANS[family].index(text.split()[-1]) if text.startswith("layout") else 0
    if text.startswith("layout"):
        return layout(spec, plan)
    if text.startswith("allocate"):
        return 1
    if text.startswith("finalize"):
        return operation(spec, plan, 1)
    if text.startswith("handoff"):
        stage, prior = map(int, re.findall(r"\d+", text))
        return phase(spec, plan, stage, prior)
    return 0


def play(task, policy):
    env = Workflow()
    obs = env.reset(task.seed, task)
    history = []
    rng = random.Random(310000 + task.seed)
    if policy == "oracle":
        spec, mode, _ = generate(task)
        decisions = iter(optimum(spec, (mode,), (1,))[1])
    for _ in range(task.budget):
        menu = env.commands()
        if policy == "oracle":
            index = next(decisions) if len(menu) > 1 else 0
        elif policy == "random":
            index = rng.randrange(len(menu))
        else:
            index = scripted(obs, menu, history if policy == "history" else [])
        history.append((obs, index, menu))
        obs, _, done, info = env.step(Action.parse(menu[index]))
        if done:
            return info["score"], history
    raise AssertionError("budget")


def validate(n=100):
    output = {}
    for family in FAMILIES:
        tasks = [Job(family, i, True, (13, 16, 20, 32)[i % 4]) for i in range(n)]
        pairs = [
            [
                Job(family, i, True, mode=int(family == "algorithms"), flag=f)
                for f in (0, 1)
            ]
            for i in range(n)
        ]
        dependent = 0
        for task in tasks:
            spec, mode, _ = generate(task)
            # Demonstrate two winning plans on the same task. Swapping only
            # their implementation layouts must destroy both solutions.
            wins = [optimum(spec, (mode,), (0, j)) for j in range(3)]
            dependent += any(
                a > 0
                and b > 0
                and x[2] != y[2]
                and not simulate(spec, mode, (*x[:2], y[2], *x[3:]))[0]
                and not simulate(spec, mode, (*y[:2], x[2], *y[3:]))[0]
                for a, x in wins
                for b, y in wins
            )
        for pair in pairs:
            (a, x), (b, y) = [play(t, "history") for t in pair]
            assert (
                a == b == 1
                and x[4][0] == y[4][0]
                and x[4][2] == y[4][2]
                and x[4][1] != y[4][1]
            )
            for t in pair:
                spec, mode, _ = generate(t)
                assert sum(optimum(spec, (mode,), (1, j))[0] > 0 for j in range(3)) == 1
        policies = ["random", "current", "history", "oracle"]
        output[family] = {
            "dependent": dependent / n,
            "tasks": n,
            "infeasible_oracle_success": mean(
                play(Job(family, i, True, impossible=True), "oracle")[0]
                for i in range(n)
            ),
            "pairs": len(pairs),
            "regular": {p: mean(play(t, p)[0] for t in tasks) for p in policies},
            "memory": {
                p: mean(play(t, p)[0] for pair in pairs for t in pair) for p in policies
            },
        }
    return output


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2))
