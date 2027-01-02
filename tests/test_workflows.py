from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import pytest
import torch

from reasoner.envs.projects import FAMILIES
from reasoner.envs.protocol import Action
from reasoner.envs.workflow import (
    Job,
    Workflow,
    generate,
    layout,
    menus,
    operation,
    simulate,
)
from reasoner.training.workflow_audit import attribution, optimum, values
from reasoner.training.workflow_study import success_mass


def execute(task, choices):
    env = Workflow()
    obs = env.reset(task.seed, task)
    steps = []
    decisions = iter(choices)
    for i in range(task.budget):
        menu = env.commands()
        j = next(decisions) if len(menu) > 1 else 0
        steps.append(SimpleNamespace(decision_id=i, menu=menu, action=j, observed=obs))
        obs, reward, done, info = env.step(Action.parse(menu[j]))
        if i < task.budget - 1:
            assert not done and reward == 0 and not obs.feedback
    assert done and info["remaining"] == 0
    return info["score"], SimpleNamespace(steps=steps)


@pytest.mark.parametrize("family", FAMILIES)
def test_strategic_dependence_and_memory_pairs(family):
    dependent = 0
    for seed in range(100):
        job = Job(family, seed, True, (13, 16, 20, 32)[seed % 4])
        spec, mode, _ = generate(job)
        plays = [optimum(spec, (mode,), (0, plan)) for plan in range(3)]
        assert execute(job, max(plays)[1])[0] == 1
        dependent += any(
            x > 0
            and y > 0
            and a[2] != b[2]
            and not simulate(spec, mode, (*a[:2], b[2], *a[3:]))[0]
            and not simulate(spec, mode, (*b[:2], a[2], *b[3:]))[0]
            for x, a in plays
            for y, b in plays
        )
    assert dependent >= 50
    pair = []
    for bit in (0, 1):
        task = Job(family, 3, True, flag=bit, mode=int(family == "algorithms"))
        spec, mode, _ = generate(task)
        # Even skipping profiling cannot permit a common alternative plan.
        assert sum(optimum(spec, (mode,), (1, p))[0] > 0 for p in range(3)) == 1
        choices = optimum(spec, (mode,), (0,))[1]
        score, ep = execute(task, choices)
        assert score == 1
        assert sum(v > 0 for v in values(spec, mode, choices[:2])) == 1
        pair.append(ep.steps)
    a, b = pair
    assert a[0].observed != b[0].observed
    assert (a[4].observed, a[4].menu) == (b[4].observed, b[4].menu)
    assert a[4].action != b[4].action


@pytest.mark.parametrize("plan,defect", [(1, False), (0, True), (1, True)])
def test_wrong_strategy_wrong_execution_and_both(plan, defect):
    job = Job("processing", 8, mode=0)
    spec, _, _ = generate(job)
    place = (layout(spec, plan) + defect) % 3
    score, ep = execute(job, (0, plan, place, 1, operation(spec, plan, 1), 0))
    truth = attribution(job, ep)
    assert score == 0
    assert bool(truth[2]["fixes"]) == bool(plan)
    assert truth[2]["type"] == "strategy"
    assert truth[4]["type"] == "execution"
    assert truth[4]["local_error"] == defect
    assert truth[4]["blocked_by_strategy"] == bool(plan)
    assert bool(truth[4]["success_fixes"]) == (defect and plan == 0)


def test_hidden_outcome_does_not_change_decision_grade():
    a = Job("processing", 5, mode=0, flag=0)
    b = replace(a, mode=1)
    choices = (1, 0, 0, 1, 0, 0)
    x, p = execute(a, choices)
    y, q = execute(b, choices)
    assert (x, y) == (1, 0)
    assert p.steps == q.steps
    truth = attribution(a, p)
    assert truth == attribution(b, q)
    assert truth[1]["type"] == "information"
    assert truth[1]["fixes"] == ["CALL profile"]
    assert truth[1]["success_values"] == pytest.approx((1, 5 / 7))
    assert truth[2]["missed_profile"] and not truth[2]["known_limits"]
    assert truth[2]["success_values"] == pytest.approx([5 / 7] * 3)
    assert not truth[2]["fixes"]


def test_unlucky_and_infeasible_outcomes_are_distinct():
    def risky(i):
        return Job("processing", i, risk=0.25, mode=0, flag=0)

    unlucky = next(risky(i) for i in range(100) if generate(risky(i))[2])
    impossible = replace(unlucky, impossible=True, risk=0)
    for task, probe, probability in [(unlucky, 0, 0.75), (impossible, 1, 0.0)]:
        score, ep = execute(task, (probe, 0, 0, 1, 0, 0))
        assert not score
        truth = attribution(task, ep)
        assert all(not r["fixes"] for r in truth.values())
        assert truth[2]["success_values"][0] == probability


def test_recovery_has_limits_and_a_price():
    task = Job("processing", 1, flag=0, mode=0)
    assert not execute(task, (0, 0, 0, 1, 1, 0))[0]
    assert execute(task, (0, 0, 0, 1, 1, 1))[0]
    assert not execute(task, (0, 0, 1, 1, 1, 1))[0]
    assert not execute(task, (0, 0, 0, 2, 0, 1))[0]
    spec, mode, _ = generate(task)
    assert values(spec, mode, (0, 0, 0, 1, 0)) == pytest.approx([0.98, 0.97])


def test_heldout_mass_matches_brute_force(agent, monkeypatch):
    job = Job("allocation", 54, transfer=True)
    spec, mode, _ = generate(job)
    wins = [
        simulate(spec, mode, c)[0]
        for c in product(*(range(len(m)) for m in menus(spec)))
    ]
    monkeypatch.setattr(
        agent, "policy", lambda obs, menu, prefix: torch.zeros(len(menu))
    )
    mass, steps = success_mass(agent, job)
    assert steps > 0 and mass == pytest.approx(sum(wins) / len(wins))
    with pytest.raises(ValueError, match="training"):
        success_mass(agent, replace(job, transfer=False))


def test_transfer_changes_implementation_at_constant_total_size():
    from reasoner.envs.workflow import Spec

    # A two-source stream straddles the boundary. A join needs grouping
    # even with unique inputs. A staged fork must retain the join team.
    for family, plan in [(0, 1), (1, 1), (2, 2)]:
        solo = Spec(family, (40,), 0, 0, False, 0.0, 0)
        pair = replace(solo, parts=(19, 21))
        original = (0, plan, layout(solo, plan), 1, operation(solo, plan, 1), 0)
        assert simulate(solo, plan, original)[0]
        assert not simulate(pair, plan, original)[0]
        new = (*original[:4], operation(pair, plan, 1), 0)
        assert simulate(pair, plan, new)[0]
