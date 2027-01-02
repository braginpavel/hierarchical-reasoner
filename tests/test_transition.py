from copy import deepcopy
from dataclasses import asdict, replace

import pytest
import torch

from reasoner.envs.protocol import Observation
from reasoner.envs.workflow import Job, Workflow
from reasoner.training.control import Setting, model
from reasoner.training.replay import replay
from reasoner.training.retrospective import Revision, condition, validate
from reasoner.training.rollout import collect
from reasoner.training.transition import decision_input


def test_delayed_recovery_distinguishes_executed_commands():
    a = model(Setting(head="menu", temperature=1))
    e = collect(a, Workflow(), Job("processing", 7), 7)
    pair = [deepcopy(e), deepcopy(e)]
    for j, ep in enumerate(pair):
        r = ep.steps[6]
        r.action = j
        r.tokens = a.bridge.tokens(r.menu[j])
        x = decision_input(a.bridge, ep.steps[7].observation, r)
        assert bytes(i for i in x if i < 256).decode().count(r.menu[j]) == 1
    assert [r.observed for r in pair[0].steps[:10]] == [
        r.observed for r in pair[1].steps[:10]
    ]

    def recover(ep):
        row, u, p = list(replay(a, ep, 6, 4))[-1]
        return u.latent, a.policy(row.observation, row.menu, p)

    with torch.no_grad():
        x, y = map(recover, pair)
        assert not torch.equal(x[0], y[0])
        assert not torch.equal(x[1], y[1])


class Recovery:
    """The output observation hides whether the preceding write was buffered."""

    def reset(self, seed, task):
        self.pending = None
        return Observation("write", "finalize")

    def commands(self):
        if self.pending is None:
            return ["CHOOSE direct", "CHOOSE buffered"]
        return ["CHOOSE commit", "CHOOSE flush"]

    def step(self, action):
        if self.pending is None:
            self.pending = action.argument == "buffered"
            return Observation("write", "pending"), 0.0, False, {}
        return (
            Observation("write", "settled"),
            float(self.pending == (action.argument == "flush")),
            True,
            {},
        )


def test_learn_recovery_from_action_with_identical_observations():
    a = model(Setting(head="menu", temperature=1))
    first = collect(a, Recovery(), Job("processing", 7), 7)
    pair = [deepcopy(first), deepcopy(first)]
    for j, e in enumerate(pair):
        e.steps[0].action = j
        e.steps[0].tokens = a.bridge.tokens(e.steps[0].menu[j])

    def recover(e):
        row, u, p = list(replay(a, e))[-1]
        return u.latent, a.policy(row.observation, row.menu, p)

    opt = torch.optim.AdamW([p for p in a.parameters() if p.requires_grad], lr=0.003)
    for _ in range(80):
        opt.zero_grad()
        lp = torch.stack([recover(ep)[1] for ep in pair])
        if lp.diag().exp().min() > 0.8:
            break
        (-lp.diag().mean()).backward()
        opt.step()
    assert lp.diag().exp().min() > 0.8


def test_only_completed_action_and_reward_enter_replay(agent):
    ep = collect(agent, Workflow(), Job("processing", 45), 45)

    def logits(ep):
        row, _, prefix = list(replay(agent, ep, 0, 6))[-1]
        return agent.policy(row.observation, row.menu, prefix)

    original = logits(ep)
    assert original[ep.steps[5].action].item() == pytest.approx(ep.steps[5].logp)
    ep.steps[5].action = (ep.steps[5].action + 1) % 3
    ep.steps[5].reward = 24.0
    ep.steps[6].observation = [-1]
    ep.steps[6].action = 100
    assert torch.equal(original, logits(ep))
    ep.steps[4].reward = 1.0
    assert not torch.equal(original, logits(ep))


def test_contradiction_must_match_public_measurement(agent):
    ep = collect(agent, Workflow(), Job("processing", 45), 45)
    row = ep.steps[4]
    assumption = f"{row.menu[row.action]} implies success=True"
    row.assumptions = [assumption]
    row.predictions = [{"variable": "success", "value": True, "confidence": 0.5}]
    ep.steps[-1].actual = "Goal work\nOutput done\nFeedback success=0\n"
    r = Revision(
        4,
        "execution",
        [1, 12],
        row.menu[(row.action + 1) % 3],
        condition(row),
        0.8,
        False,
        "success",
        [1],
        [12],
        assumption,
        "contradiction",
    )

    def check(rev):
        return validate(ep, [asdict(rev)]).rejected

    assert not check(r)
    for j in [1, 6]:
        assert check(replace(r, evidence=[1, j], contradictory_evidence=[j]))
    assert check(replace(r, assumption="unobserved"))
    ep.steps[-1].actual = "Goal work\nOutput done\nFeedback success=1\n"
    assert check(r)
    independent = replace(
        r,
        assumption="",
        contradicted="",
        basis="context",
        evidence=[1],
        contradictory_evidence=[],
    )
    assert not check(independent)
    assert check(replace(independent, evidence=[7], supporting_context=[7]))
