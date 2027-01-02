from dataclasses import replace
from itertools import product

import pytest
import torch

from reasoner.envs.context import (
    EXCEPTION,
    FAMILIES,
    KINDS,
    MODES,
    answer,
    correction,
    generate,
    match,
    submit,
)
from reasoner.training.adaptation import (
    competent,
    matched,
    preservation,
    training_buffer,
    update,
)
from reasoner.training.contextual import Student
from reasoner.training.foundation import fit
from reasoner.training.transition import recurrent_input


def test_matched_triples_and_splits():
    combos = {}
    templates = {}
    for split in ("train", "dev", "test"):
        combos[split] = set()
        templates[split] = set()
        for i in range(90):
            group = generate(
                split, 9, i, delayed=i % 2 == 0, composition=split != "train"
            )
            case = group[0]
            assert all(replace(c, value=case.value) == case for c in group)
            assert {answer(c) for c in group} == {0, 1, 2}
            assert all(answer(c.rename()) == answer(c) for c in group)
            if case.delayed:
                assert len({c.history()[-1][0].text() for c in group}) == 1
            combos[split].add((case.family, case.kind, case.mode, case.field))
            templates[split].add(case.template)
        assert {(f, k) for f, k, m, a in combos[split]} == set(product(FAMILIES, KINDS))
        assert not any(m == EXCEPTION for f, k, m, a in combos[split])
    for split in ("dev", "test"):
        assert not combos[split] & combos["train"]
        assert not templates[split] & templates["train"]
    assert not combos["test"] & combos["dev"]
    assert not templates["test"] & templates["dev"]


@pytest.mark.parametrize("mode", ["M0", "M1", "M2", "M3"])
def test_policy_is_menu_equivariant_and_frozen(mode):
    s = Student(mode, 3)
    cases = generate("train", 2, 4, True)
    p = s.prepare(cases)
    lp, _ = s(p)
    other, _ = s(s.prepare([replace(c, menu=c.menu[::-1]) for c in cases]))
    torch.testing.assert_close(lp, other.flip(1), atol=2e-6, rtol=1e-5)
    if mode == "M3":
        torch.testing.assert_close(lp[0], lp[1])
    (-lp[0, 1]).backward()
    assert any(
        p.grad is not None and p.grad.norm() > 0
        for p in s.agent.core.blocks.parameters()
    )
    assert all(
        not p.requires_grad and p.grad is None
        for b in s.agent.core.blocks
        for module in (b.bank, b.selector)
        for p in module.parameters()
    )
    assert all(
        not p.requires_grad and p.grad is None for p in s.agent.bridge.lm.parameters()
    )


def test_batched_recurrence_matches_forced_online_steps():
    s = Student("M0", 0)
    cases = generate("train", 3, 0, True)
    b = s.prepare(cases)
    a = s.agent
    state = a.core.start()
    for i, (obs, prev, reward) in enumerate(cases[0].history()):
        current = a.bridge.tokens(obs.text())
        ids = {
            j: xs[0].tolist()
            for j, xs in enumerate(b.ids[i])
            if i % a.core.c.hold[j] == 0
        }
        u, p = a.advance(
            recurrent_input(a.bridge, current, prev, reward), state, [-1], forced=ids
        )
        state = u.state
    a.menu_head = s.head
    torch.testing.assert_close(
        a.policy(current, cases[0].menu, p), s(b)[0][0], atol=1e-5, rtol=1e-5
    )


def test_preservation_is_training_only_and_kl_has_the_right_direction():
    s = Student("M1", 0)
    assert len(training_buffer()) == 128
    batch = s.prepare(training_buffer()[:16])
    with torch.no_grad():
        ref = s(batch)[0]
    lp = ref.roll(1, dims=-1).requires_grad_()
    kl = preservation(lp, ref, batch)
    torch.testing.assert_close(kl, ((ref - lp) * ref.exp()).sum(1).mean())
    assert kl > 0
    kl.backward()
    assert lp.grad.norm() > 0
    with pytest.raises(ValueError):
        preservation(lp, ref, replace(batch, split="test"))
    with pytest.raises(ValueError):
        preservation(lp, lp, batch)
    with pytest.raises(ValueError):
        update(s, batch, 0, -1.0, 1, "R2", batch, ref, 0.0)


def test_one_submission_reveals_new_contract():
    import random

    rng = random.Random(67)
    for i in range(36):
        c = generate("source", 5, i)[0]
        action = match(c.menu, c.field, c.value)
        reward, feedback = submit(c, action)
        target = correction(c.history()[0][0], c.menu, feedback)
        assert reward == -1 and target != action and target == answer(c)
        r, k = matched(c, target, rng, False)
        assert replace(r, mode=k.mode) == k and k.mode in MODES
        assert r.menu[answer(r)] == c.menu[target] and answer(k) != answer(r)
        with pytest.raises(ValueError):
            submit(k, action)


def test_foundation_smoke_and_competence_checks():
    curve = list(fit("M3", 1, limit=100))
    assert len(curve) == 2 and curve[1]["train_tokens"] > 0
    assert not competent(curve[1])
    base = {
        "accuracy": 0.91,
        "family": {"a": 0.8},
        "complete": 0.75,
        "relevant_tv": 0.6,
        "irrelevant_tv": 0.02,
    }
    assert competent(base)
    assert not competent({**base, "family": {"a": 0.799}})


def test_six_arms_use_one_submission_and_restore_model(monkeypatch):
    from reasoner.training import adaptation

    # Sharpen a random policy only in this protocol test to get an eligible
    # greedy failure without training a full checkpoint inside the test suite.
    s = Student("M1", 0)
    forward = s.forward

    def sharp(batch):
        lp, v = forward(batch)
        return (lp * 100).log_softmax(-1), v

    monkeypatch.setattr(s, "forward", sharp)
    initial = {k: p.clone() for k, p in s.state_dict().items()}
    actions = []

    def count(case, action):
        actions.append(action)
        assert case.split == "source" and len(actions) == 1
        return submit(case, action)

    monkeypatch.setattr(adaptation, "submit", count)
    ids = []

    def verify(
        student, src, action, reward, target, arm, buffer, reference, coefficient
    ):
        assert all(torch.equal(initial[k], p) for k, p in student.state_dict().items())
        assert buffer.split == "train" and len(buffer.actions) == 16
        ids.append(id(src))
        return update(
            student, src, action, reward, target, arm, buffer, reference, coefficient
        )

    monkeypatch.setattr(adaptation, "update", verify)
    (record,) = adaptation.experiment(s, 0, 1, [10.0])
    assert actions == [record["action"]] and record["reward"] == -1
    assert len(ids) == 5 and len(set(ids)) == 1
    assert (
        record["cost"]["R2"]["replay_positions"]
        == record["cost"]["R5"]["replay_positions"]
        > 0
    )
    assert all(torch.equal(initial[k], p) for k, p in s.state_dict().items())
