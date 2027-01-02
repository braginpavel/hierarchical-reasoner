from dataclasses import replace

import pytest
import torch

from reasoner.envs.conditions import CANDIDATES, FLAGS, RESERVED, World, default
from reasoner.training.condition_fit import dataset, fit, loss
from reasoner.training.condition_study import identify, score
from reasoner.training.conditions import Memory, Selector, matches, mix
from reasoner.training.contextual import Student


def observed(world):
    order = world.source()
    return world.observe(order, default(order.case))


def test_hidden_conditions_and_paired_catalogs():
    assert len(FLAGS) == 729 and len(CANDIDATES) == 21
    seen = {
        split: {World(split, i).indices for i in range(500)}
        for split in ("train", "dev", "test")
    }
    assert seen["train"] == seen["dev"] == set(CANDIDATES) - set(RESERVED)
    assert seen["test"] == set(CANDIDATES[:6]) | set(RESERVED)
    for i in range(50):
        w = World("test", i)
        pub = observed(w)
        assert pub == observed(World("test", i))
        assert 8 <= len(pub.history) <= 32
        assert all(r.action == r.correct and not r.switched for r in pub.history)
        assert pub.failure.action != pub.failure.correct
        q = w.queries(pub.failure.order)
        assert len(q) == 40
        assert all(x.case.value != pub.failure.order.case.value for x in q)
        assert sum(w.applies(x.flags) for x in q[-10:]) == 5
        for j in range(10):
            a, b, c = q[j], q[j + 10], q[j + 20]
            assert a.case == b.case == c.case
            assert w.applies(a.flags) and w.applies(c.flags) and not w.applies(b.flags)
            assert w.labels([a]) == w.labels([c]) != w.labels([b])
            for x in (b, c):
                assert sum(f != g for f, g in zip(a.flags, x.flags, strict=True)) == 1


def test_elimination_and_probe_is_optimal_without_access_to_rule():
    worlds = [World("test", i) for i in range(50)]
    identified = 0
    for world in worlds:
        pub = observed(world)
        memory = Memory.build(pub)
        truth = CANDIDATES.index(world.indices)
        assert memory.survivors[truth]
        assert memory.support[-1].all() and not memory.opposition[-1].any()
        assert memory.features.shape == (21, 8)
        assert memory.symbolic().sum().item() == pytest.approx(1.0)
        assert memory.least_pair(1).nonzero().numel() == 1
        if memory.survivors.sum() == 1:
            identified += 1
            assert memory.symbolic()[truth] == 1
            continue
        flags = memory.choose_probe(7, True)
        choices = [
            v for v in FLAGS if v not in {r.order.flags for r in memory.observations}
        ]
        counts = matches(memory.key, choices)[:, memory.survivors].sum(1)
        imbalance = (memory.survivors.sum() - 2 * counts).abs()
        assert imbalance[choices.index(flags)] == imbalance.min()
        for active in (False, True):
            probe = world.probe(memory.choose_probe(7, active))
            updated = Memory.build(pub, probe)
            assert updated.survivors[truth]
            assert (updated.survivors <= memory.survivors).all()
            assert len(updated.observations) == len(memory.observations) + 1
    assert 0 < identified < len(worlds)


def test_same_public_history_different_hidden_world():
    # A single flag trigger and its conjunction with any other flag fit this history.
    w = World("test", 0)
    pub = observed(w)
    memory = Memory.build(pub)
    assert memory.survivors.sum() >= 6
    alternate = World("test", 1)
    pair = next(p for p in RESERVED if w.indices[0] in p)
    alternate.indices = pair
    alternate.values = tuple(memory.key[j] for j in pair)
    for r in memory.observations:
        assert alternate.settle(r.order, r.action) == r
    before = memory.features.clone()
    w.queries(pub.failure.order)
    assert torch.equal(before, memory.features)
    # Solver names and private batch bookkeeping cannot affect the selector.
    changed = replace(pub.failure.order.case, split="no-learn", noise="line2")
    other = replace(
        pub,
        failure=replace(pub.failure, order=replace(pub.failure.order, case=changed)),
    )
    assert torch.equal(before, Memory.build(other).features)


def test_mixture_and_tie_scoring():
    ordinary = torch.tensor([[0.8, 0.1, 0.1], [0.3, 0.3, 0.4]])
    swapped = ordinary.flip(1)
    m = torch.tensor([[True, False], [True, True]])
    w = torch.tensor([0.25, 0.75])
    p = mix(w, m, ordinary, swapped)
    torch.testing.assert_close(p[0], 0.25 * swapped[0] + 0.75 * ordinary[0])
    torch.testing.assert_close(p[1], swapped[1])
    assert identify(torch.ones(4) / 4, 2)["trigger"] == 0.25
    assert identify(torch.tensor([0.0, 1.0]), 1)["trigger_brier"] == 0


def test_selector_permutation_gradients_and_frozen_solver():
    solver = Student("M1", 0).requires_grad_(False)
    initial = {k: p.clone() for k, p in solver.state_dict().items()}
    (train,) = dataset([solver], "train", 24)
    (dev,) = dataset([solver], "dev", 12)
    with pytest.raises(ValueError):
        dataset([solver], "test", 8)
    net = Selector()
    objective = loss(net, train)
    objective.backward()
    assert net.net[0].weight.grad.norm() > 0
    assert all(p.grad is None for p in solver.parameters())
    assert all(torch.equal(p, initial[k]) for k, p in solver.state_dict().items())
    x = train[0]
    perm = torch.randperm(21)
    torch.testing.assert_close(net(x)[:, perm], net(x[:, perm]))
    frozen, curve, _ = fit(train, dev, 0, epochs=2)
    assert len(curve) == 2 and not any(p.requires_grad for p in frozen.parameters())


def test_pair_needs_both_and_controls_are_scored_separately():
    labels = [0, 0, 1, 1, 0, 0, 0, 1]
    p = torch.eye(3)[labels]
    p[2] = torch.tensor([1.0, 0.0, 0.0])
    metrics = score(p, labels, torch.tensor([1, 1, 0, 0, 1, 1, 1, 0], dtype=torch.bool))
    assert metrics["paired"] == 0.5 and metrics["fresh"] == 1
    assert metrics["unaffected"] == pytest.approx(2 / 3)


def test_report_clusters_by_source_and_rejects_repeated_trials():
    from pathlib import Path
    from runpy import run_path

    analysis = run_path(str(Path(__file__).parents[1] / "scripts/report_conditions.py"))
    rows = []
    for trial, value in enumerate([0.0, 1.0]):
        stats = {
            "paired": value,
            "fresh": value,
            "unaffected": 1.0,
            "action_brier": 0.0,
        }
        rows.append(
            {
                "trial": trial,
                "seed": trial,
                "metrics": {
                    "frozen": stats,
                    "one_learned": dict(stats, trigger=value, confidence=value),
                    "one_symbolic": dict(stats, trigger=value, confidence=value),
                },
                "learned_contradicted_mass": 0.0,
                "learned_top_history_matches": 0,
            }
        )
    # Each seed contributes one complete episode on every draw.
    group = analysis["group"](rows, 50)
    assert group["methods"]["frozen"]["paired"] == [0.5, 0.5, 0.5]
    assert group["differences"]["one_learned-one_symbolic"]["paired"] == [0.0, 0.0, 0.0]
    assert analysis["gate"]({"paired": 0.8, "fresh": 0.8, "loss": 0.01})
    assert not analysis["gate"]({"paired": 1.0, "fresh": 1.0, "loss": 0.011})
    with pytest.raises(ValueError, match="duplicate source"):
        analysis["report"](rows + rows)
