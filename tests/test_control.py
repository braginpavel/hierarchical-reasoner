from copy import deepcopy
from itertools import product

import pytest
import torch

from reasoner.envs.fixtures import FAMILIES, KINDS, Fixture, Order, public_correction
from reasoner.training import control
from reasoner.training.control import Setting, context, model, outcomes, run, source
from reasoner.training.rollout import collect


def test_public_rules_and_negative_control_are_unambiguous():
    for family, kind, requirement in product(FAMILIES, KINDS, range(3)):
        for seed in range(10):
            order = Order(seed, family, kind, requirement)
            obs, menu = order.card()
            assert len(set(menu)) == 3
            assert public_correction(obs.text(), menu, "failed") == requirement
            with pytest.raises(ValueError):
                public_correction(obs.text(), menu, "passed")


@pytest.mark.parametrize("head", ["decoder", "menu"])
def test_decision_replay_and_gradient_isolation(head):
    a = model(Setting(head=head))
    ep, task, correct, wrong, _ = source(a, 0, 20000)
    lp, _, prefix = context(a, ep)
    row = ep.steps[1]
    assert len({correct, wrong, row.action}) == 3
    assert lp[row.action].item() == pytest.approx(row.logp)
    assert lp.exp().sum().item() == pytest.approx(1)
    poisoned = deepcopy(ep)
    poisoned.steps[1].actual = "leak"
    poisoned.steps[1].target = [-999]
    poisoned.steps[2].observation = [-999]
    poisoned.steps[-1].reward = 9999
    poisoned.steps[-1].actual = "leak"
    assert torch.equal(context(a, poisoned)[0], lp)
    prefix.retain_grad()
    (-lp[correct]).backward()
    assert prefix.grad.norm() > 0
    assert any(
        p.grad is not None and p.grad.norm() > 0 for p in a.core.memory.parameters()
    )
    assert a.bridge.project.weight.grad.norm() > 0
    for module in [a.bridge.lm] + [
        m for b in a.core.blocks for m in (b.bank, b.selector)
    ]:
        assert all(not p.requires_grad and p.grad is None for p in module.parameters())
    heldout = Order(23, task.family, task.kind, correct, "related")
    with pytest.raises(ValueError, match="transfer"):
        collect(a, Fixture(), heldout, 23)


def test_paired_updates_never_execute_an_alternative(monkeypatch):
    visits = {}
    starts = []
    step = Fixture.step
    optimize = control.optimize

    def check_step(self, action):
        assert self.task.style == "source"
        key = (self.task.id, self.i)
        assert key not in visits
        visits[key] = action
        return step(self, action)

    def check_update(a, ep, target, arm, s, named, callback):
        starts.append((deepcopy(ep), control.flat([p.detach() for _, p in named])))
        trace = optimize(a, ep, target, arm, s, named, callback)
        assert starts[-1][0] == ep
        return trace

    monkeypatch.setattr(Fixture, "step", check_step)
    monkeypatch.setattr(control, "optimize", check_update)
    r = run(Setting(head="menu", temperature=1, steps=2), 5, 20005)
    assert all(ep == starts[0][0] and torch.equal(p, starts[0][1]) for ep, p in starts)
    assert len(starts) == 4
    assert len(visits) == r["interactions"] == 4 * (r["excluded_successes"] + 1)
    assert r["R0"]["update_norm"] == 0
    assert r["diagnostics"]["retro"]["norm"] > 0
    assert -1 <= r["diagnostics"]["rl_retro_cos"] <= 1
    assert len({r[arm]["train_tokens"] for arm in ("R1", "R2", "R3", "R4")}) == 1
    for arm in ("R1", "R2", "R3", "R4"):
        assert r[arm]["update_norm"] > 0
        assert len(r[arm]["steps"]) == 2
        for m in (r[arm]["steps"][0]["measurement"], r[arm]["measurement"]):
            assert all(
                len(m[k]) == 10 for k in ("related", "control_same", "control_correct")
            )
        o = outcomes(r, arm)
        assert o["source"] + o["original"] + o["other"] == pytest.approx(1)
