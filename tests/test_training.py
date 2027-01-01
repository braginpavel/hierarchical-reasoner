import pytest
import torch

from reasoner.envs.toy import RECALL, TASKS, RecallToy, Task, Toy
from reasoner.training.evaluation import evaluate
from reasoner.training.reflection import reflect
from reasoner.training.replay import replay
from reasoner.training.rollout import collect, read
from reasoner.training.trainer import Schedule, Trainer, duration_target


class Scripted(Toy):
    script = (
        "BEGIN plan",
        "BEGIN sub",
        "THINK test",
        "END",
        "END",
        "WRITE inc",
        "SUBMIT code",
    )

    def commands(self):
        return [self.script[self.task.budget - self.left]]


def test_scopes(agent, tmp_path):
    task = Task("tree", "linear", ("inc",), 7)
    ep = collect(agent, Scripted(), task, 5, 2)
    assert [r.parent for r in ep.steps] == [-1, 0, 1, 1, 0, -1, -1]
    assert ep.steps[-1].info["score"] == 1
    assert ep.steps[2].concepts[1]["logp"] is None
    assert ep.steps[5].concepts[1]["scope"] == -1
    assert ep.steps[5].concepts[1]["logp"] is not None
    path = tmp_path / "trace"
    ep.append(path)
    ep.append(path)
    assert list(read(path)) == [ep, ep]
    assert len(ep.snapshots) == 3
    full = list(replay(agent, ep))
    window = list(replay(agent, ep, 3, 4))
    assert len(window) == 4
    for (_, u, p), (row, v, q) in zip(full[3:], window):
        torch.testing.assert_close(p, q)
        for j, d in v.draws.items():
            assert d.logp.item() == pytest.approx(row.concepts[j]["logp"], abs=1e-5)
    assert duration_target(ep.steps, 5, 7, 0.5, 0) == pytest.approx(-0.02 + 0.5 * 0.98)
    assert duration_target(ep.steps, 0, 2, 0.5, 2) == pytest.approx(-0.03 + 0.25 * 2)


def test_reproduction_and_no_future(agent):
    ep = collect(agent, RecallToy(), RECALL[0], 13)
    torch.rand(100)
    assert ep == collect(agent, RecallToy(), RECALL[0], 13)
    assert (
        ep.steps[1].observation
        == collect(agent, RecallToy(), RECALL[1], 13).steps[1].observation
    )
    before = next(replay(agent, ep))[2]
    ep.steps[1].observation = [2]
    ep.steps[0].actual = "future"
    ep.steps[0].target = [1]
    after = next(replay(agent, ep))[2]
    torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_update_isolation_and_splits(agent, tmp_path):
    t = Trainer(agent, {"linear"}, Schedule(bank_interval=0))
    ep = collect(agent, RecallToy(), RECALL[0], 3)
    selector = agent.core.blocks[0].selector.net[-1].weight
    bank = agent.core.blocks[0].bank
    original = bank.weight.clone()
    t.policy_loss(ep).backward()
    assert selector.grad.norm() > 0 and bank.weight.grad is None
    old = selector.detach().clone()
    t.batch(RecallToy(), RECALL, 9)
    assert torch.equal(original, bank.weight) and not torch.equal(old, selector)
    with pytest.raises(ValueError, match="stale"):
        t.policy_loss(ep)
    fast = [w.detach().clone() for w in t.fast]
    t.update_bank(ep)
    assert all(torch.equal(w, v) for w, v in zip(t.fast, fast))
    assert not bank.weight.requires_grad and int(bank.version) == 1
    changed = (original != bank.weight).any(1).nonzero().flatten().tolist()
    assert set(changed) == set(ep.steps[0].concepts[0]["ids"])
    t.save(tmp_path / "checkpoint")
    assert (
        torch.load(tmp_path / "checkpoint", weights_only=True)["model"][
            "core.blocks.0.bank.version"
        ]
        == 1
    )
    with pytest.raises(ValueError):
        t.batch(Toy(), TASKS, 2)
    with pytest.raises(ValueError):
        evaluate(t, Toy(), TASKS, [1])
    ep.split = "heldout"
    with pytest.raises(ValueError):
        t.bootstrap([ep])


def test_reflection(agent):
    class Early(Toy):
        def commands(self):
            return ["WRITE inc"] if not self.program else ["SUBMIT code", "CALL test"]

    ep = next(
        e
        for i in range(50)
        if len((e := collect(agent, Early(), TASKS[1], i)).steps) == 2
    )
    (r,) = reflect(ep)
    assert r.alternative == "CALL test" and r.evidence == (1,)
    assert Trainer(agent, {"linear"}).auxiliary(ep, r).requires_grad


def test_lora_control(agent):
    from reasoner.training.lora import LoRAControl

    base = agent.bridge.lm.layer.linear1.weight.detach().clone()
    c = LoRAControl(agent, {"linear"})
    c.batch(RecallToy(), RECALL, 3, bootstrap=True)
    c.batch(Toy(), TASKS[:2], 4)
    layer = agent.bridge.lm.layer.linear1
    assert torch.equal(base, layer.parametrizations.weight.original)
    assert not torch.equal(base, layer.weight)
    assert all(not w.requires_grad for w in agent.core.parameters())


def test_burn_in_uses_current_weights(agent):
    ep = collect(agent, Scripted(), Task("tree", "linear", ("inc",), 7), 5, 1)
    first = next(replay(agent, ep, 3, 4))[2]
    ep.snapshots["2"] = [[float("nan")]]
    with torch.no_grad():
        agent.core.memory.initial[:, 0].add_(1)
    _, _, p = next(replay(agent, ep, 3, 4))
    assert not torch.equal(first, p) and torch.isfinite(p).all()
    torch.testing.assert_close(p, list(replay(agent, ep))[3][2])
    p.sum().backward()
    assert agent.core.memory.initial.grad is None
    assert agent.core.memory.gate.weight.grad.norm() > 0
