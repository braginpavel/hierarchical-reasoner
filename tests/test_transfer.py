import copy
from dataclasses import asdict, replace

import pytest
import torch

from reasoner.envs.projects import PROBE, Project, Projects
from reasoner.envs.toy import TASKS, Toy
from reasoner.training.experiment import trial
from reasoner.training.replay import replay
from reasoner.training.retrospective import (
    ExternalTeacher,
    LocalTeacher,
    Report,
    Revision,
    condition,
    public_trace,
    validate,
)
from reasoner.training.rollout import collect, read
from reasoner.training.single_failure import Learner, retrospective_loss, targets
from reasoner.training.trainer import Schedule, Trainer


class MockTeacher(LocalTeacher):
    """Select the first legal option, with no simulator access."""

    def __init__(self):
        self.queries = []

    def rank(self, prompt, n):
        self.queries.append(prompt)
        return torch.arange(n, 0, -1).float().softmax(0), len(prompt)


def example(agent):
    return collect(agent, Projects(), Project("processing", 0), 1)


def correction(ep):
    row = ep.steps[-4]
    return Revision(
        row.decision_id,
        "execution",
        [len(ep.steps) - 1],
        row.menu[1 - row.action],
        condition(row),
        0.91,
        False,
    )


def test_scope_and_teacher_views(agent, tmp_path):
    ep = example(agent)
    ep.append(tmp_path / "episodes")
    assert ep == next(read(tmp_path / "episodes"))
    assert ep.steps[-4].parent == ep.steps[-6].decision_id
    assert ep.steps[-6].parent == 0
    assert all(r.expected and r.observed and r.concepts for r in ep.steps)
    assert all(a.actual == b.observed for a, b in zip(ep.steps, ep.steps[1:]))
    ep.steps[-1].info["private"] = "SECRET"
    teacher = MockTeacher()
    report = teacher.reflect(ep, "D")
    assert len(report.revisions) >= 2 and not report.rejected
    assert "Outer scope findings" in teacher.queries[-1]
    assert (
        "SECRET" not in teacher.queries[-1]
        and ep.steps[-1].expected in teacher.queries[-1]
    )
    assert '"parent"' in teacher.queries[-1]
    teacher.reflect(ep, "C")
    assert all(
        x not in teacher.queries[-1]
        for x in ('"parent"', "BEGIN ", "Outer scope findings")
    )
    with pytest.raises(PermissionError):
        ExternalTeacher(None)
    teacher = ExternalTeacher(
        lambda trace, arm: ([asdict(correction(ep))], 10), enabled=True
    )
    assert teacher.reflect(ep, "D") == Report([correction(ep)], tokens=10)
    assert "info" not in public_trace(ep, True)[0]


def test_reject_bad_evidence_and_hindsight(agent):
    ep = example(agent)
    r = correction(ep)
    for invalid in [
        {"evidence": []},
        {"evidence": [-1]},
        {"decision_id": True},
        {"confidence": float("nan")},
        {"confidence": 2},
        {"abstain": True},
        {"failure_type": "made_up"},
        {"proposed_alternative": "CALL test"},
        {"applicability": ep.steps[-1].actual},
    ]:
        assert validate(ep, [{**asdict(r), **invalid}]).rejected == 1
    assert validate(ep, [{}, None, asdict(r), asdict(r)]).rejected == 3
    # In a pre-profile observation either concrete strategy could be hindsight.
    plan = ep.steps[1]
    plan.action = 0
    diagnostic = Revision(
        1, "information", [len(ep.steps) - 1], PROBE, condition(plan), 0.7, False
    )
    assert validate(ep, [asdict(diagnostic)]).revisions == [diagnostic]
    hindsight = replace(
        diagnostic, failure_type="strategy", proposed_alternative=plan.menu[1]
    )
    assert validate(ep, [asdict(hindsight)]).rejected == 1
    abstain = replace(
        diagnostic, abstain=True, proposed_alternative="", failure_type="uncertain"
    )
    assert targets(ep, Report([abstain]), "D", 0.5) == {}


def test_student_gradients_ignore_future_and_rewards(agent):
    ep = example(agent)
    r = correction(ep)
    learner = Learner(agent, "D", Schedule(window=4))
    labels = targets(ep, Report([r]), "D", 0.4)
    assert labels[r.decision_id].weight == 0.4

    def gradients():
        learner.opt.zero_grad(set_to_none=True)
        _, loss = learner.backward(ep, labels, False)
        return loss, [p.grad.clone() for p in learner.fast if p.grad is not None]

    loss, first = gradients()
    row, _, prefix = list(replay(agent, ep, r.decision_id - 3, 4))[-1]
    lp = agent.policy(row.observation, row.menu, prefix)
    assert loss == pytest.approx(-0.4 * lp[1 - row.action].item())
    assert retrospective_loss(lp, row, labels[r.decision_id]).item() == loss
    assert agent.bridge.output.weight.grad.norm() > 0
    assert agent.core.memory.gate.weight.grad.norm() > 0
    for block in agent.core.blocks:
        for p in [*block.selector.parameters(), block.bank.weight]:
            assert not p.requires_grad and p.grad is None
    assert all(
        p.grad is None and not p.requires_grad for p in agent.bridge.lm.parameters()
    )
    ep.steps[r.decision_id].actual = "HINDSIGHT"
    ep.steps[-1].reward = 999.0
    for later in ep.steps[r.decision_id + 1 :]:
        later.observation = [999999]
    other, second = gradients()
    assert other == loss and all(
        torch.equal(x, y) for x, y in zip(first, second, strict=True)
    )


def test_older_replay_and_reward_separation(agent):
    learner = Learner(agent, "D")
    ep = example(agent)
    original = copy.deepcopy(ep)
    first = learner.update(ep, Report([correction(ep)]))
    assert original == ep and not first["replay_loss"]
    with pytest.raises(ValueError, match="stale"):
        learner.update(ep, Report([]))
    new = example(agent)
    assert learner.update(new, Report([]))["replay_loss"] > 0
    held = example(agent)
    held.split = "heldout"
    with pytest.raises(ValueError):
        learner.update(held, Report([]))


def test_legacy_call_test_is_opt_in(agent):
    trainer = Trainer(agent, {"linear"})

    class Early(Toy):
        def commands(self):
            return ["WRITE inc"] if not self.program else ["SUBMIT code", "CALL test"]

    seed = next(
        i for i in range(50) if len(collect(agent, Early(), TASKS[1], i).steps) == 2
    )
    episodes, metrics = trainer.batch(Early(), [TASKS[1]], seed)
    assert episodes[0].steps[-1].info["score"] == 0
    assert not trainer.revisions and "retrospective" not in metrics


def test_paired_trial(agent, monkeypatch):
    weights = copy.deepcopy(agent.state_dict())
    calls = []
    original = Projects.reset

    def reset(self, seed, task):
        calls.append(task)
        return original(self, seed, task)

    monkeypatch.setattr(Projects, "reset", reset)
    results = trial(
        agent, MockTeacher(), "allocation", 3, Schedule(), probes=1, impossible=True
    )
    assert sum(not t.transfer for t in calls) == 1
    assert [r["arm"] for r in results] == list("ABCD")
    assert len({r["train_tokens"] for r in results}) == 1
    assert len({r["rl_loss"] for r in results}) == 1
    assert results[0]["retro_loss"] == 0 and results[1]["targets"] >= 3
    assert all(r["after"]["impossible_success"] == 0 for r in results)
    assert all(
        r["after"]["scores"][0] == r["after"]["solvable_accuracy"] for r in results
    )
    assert results[-1]["audit"]["false_revision_rate"] > 0
    assert all(torch.equal(w, weights[n]) for n, w in agent.state_dict().items())


def test_enumeration_is_heldout_only(agent, monkeypatch):
    from reasoner.envs.projects import generate
    from reasoner.training.path_probability import success_probability

    with pytest.raises(ValueError):
        success_probability(agent, Project("algorithms", 0))
    with pytest.raises(ValueError):
        success_probability(agent, Project("algorithms", 0, True, 32))
    monkeypatch.setattr(
        agent, "policy", lambda obs, menu, prefix: torch.zeros(len(menu))
    )
    task = Project("algorithms", 3, True)
    p, n = success_probability(agent, task)
    # A fair binary choice after profiling, and two uniform implementation choices.
    assert sum(generate(task).fits(i) for i in range(2)) == 1
    assert (
        p == pytest.approx(sum(generate(task).checks[1].valid) / 12) and n > task.budget
    )
    assert success_probability(agent, replace(task, impossible=True))[0] == 0


def test_routing_is_frozen_even_when_features_change(agent):
    from reasoner.training.routing import FrozenSelection

    routing = FrozenSelection(agent)
    task = Project("processing", 7)
    before = collect(agent, Projects(), task, 8)
    with torch.no_grad():
        agent.bridge.project.weight.mul_(-10)
    # Condition on matching action histories. The first draw is always comparable.
    after = collect(agent, Projects(), task, 8, routing=routing)
    for a, b in zip(before.steps, after.steps):
        if a.observation != b.observation:
            break
        assert a.concepts == b.concepts
        for block, c in enumerate(b.concepts):
            assert (
                c["selection_logp"]
                == after.steps[c["selected_at"]].concepts[block]["logp"]
            )
        if a.action != b.action:
            break


def test_offline_transformers_teacher(tmp_path, agent):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    vocab = {chr(i): i for i in range(128)}
    vocab["<eos>"] = 128
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>")
    tokenizer.save_pretrained(tmp_path)
    lm = GPT2LMHeadModel(
        GPT2Config(
            n_layer=1,
            n_head=1,
            n_embd=8,
            n_positions=8192,
            vocab_size=129,
            bos_token_id=128,
            eos_token_id=128,
        )
    )
    lm.save_pretrained(tmp_path)
    teacher = LocalTeacher.load(tmp_path)
    report = teacher.reflect(example(agent), "D")
    assert report.tokens and report.revisions and report.rejected == 0
    assert all(not p.requires_grad for p in teacher.lm.parameters())


def test_heldout_guard(agent):
    with pytest.raises(ValueError, match="transfer project"):
        collect(agent, Projects(), Project("processing", 7, True), 1)
