from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from reasoner.envs.workflow import Job, Workflow
from reasoner.training import workflow_study
from reasoner.training.control import Setting, model
from reasoner.training.replay import replay
from reasoner.training.retrospective import grounded
from reasoner.training.rollout import collect
from reasoner.training.scoped_teacher import reflect
from reasoner.training.single_failure import Learner, targets
from reasoner.training.trainer import Schedule


class TestRanker:
    """Select a specific earlier observation and assumption without simulator access."""

    def rank(self, prompt, n):
        self.queries.append(prompt)
        choice = int(
            "Strongest evidence step" in prompt or "Which prediction" in prompt
        )
        p = torch.zeros(n)
        p[min(choice, n - 1)] = 1
        return p, len(prompt)


def test_forecast_precedes_each_action_and_is_replayable(monkeypatch, agent):
    env = Workflow()
    forecast = agent.forecast
    step = env.step
    events = {}

    def record(current, command, prefix, past):
        assert len(past) == env.index
        result = forecast(current, command, prefix, past)
        events[env.index] = (command, result)
        return result

    def check(action):
        if len(env.commands()) > 1:
            assert events[env.index][0] == action.verb + " " + action.argument
        return step(action)

    monkeypatch.setattr(agent, "forecast", record)
    monkeypatch.setattr(env, "step", check)
    ep = collect(agent, env, Job("processing", 7), 7)
    assert len(events) == 6 and ep.steps[4].parent == 3 and ep.steps[3].parent == 0
    with torch.no_grad():
        for row, _, prefix in replay(agent, ep):
            lp = agent.policy(row.observation, row.menu, prefix)
            assert lp[row.action].item() == pytest.approx(row.logp)
            if row.decision_id in events:
                assert events[row.decision_id][1] == (row.predictions, row.evidence)
                assert row.assumptions and row.evidence
                assert all(0 <= j < row.decision_id for j in row.evidence)
                assert all(0 <= p["confidence"] <= 1 for p in row.predictions)
                assert all(h["ids"] and h["selection_logp"] <= 0 for h in row.concepts)


def test_same_transcript_different_enclosing_findings(agent):
    ep = collect(agent, Workflow(), Job("algorithms", 2), 2)
    ep.steps[2].info["private"] = "SECRET"
    original = deepcopy(ep)
    teacher = TestRanker()
    queries = {}
    for arm in "CDS":
        teacher.queries = []
        report, findings = reflect(teacher, ep, arm, donor={0: ["U", "F"]})
        queries[arm] = teacher.queries
        assert report.calls == len(teacher.queries) == 18
        assert all(
            r.supporting_context == [1]
            and (
                r.basis == "context" or r.contradictory_evidence == [len(ep.steps) - 1]
            )
            for r in report.revisions
        )
        assert all("SECRET" not in p and ep.task_id not in p for p in teacher.queries)
        assert all(t.weight == 0.3 for t in targets(ep, report, arm, 0.3).values())
        assert ep == original
    assert queries["D"][:6] == queries["C"][:6] == queries["S"][:6]
    for c, d, s in zip(*queries.values(), strict=True):
        assert len(c) == len(d) == len(s)
        assert (
            c.split("Enclosing findings")[0]
            == d.split("Enclosing findings")[0]
            == s.split("Enclosing findings")[0]
        )
    assert "Enclosing findings X X" in queries["C"][-1]
    assert "Enclosing findings U F" in queries["S"][-1]
    assert "Enclosing findings " + " ".join(findings[0]) in queries["D"][-1]
    assert not grounded(replace(ep.steps[2], observed="limits=unknown"))


def test_study_restore_paired_costs_and_evaluation_boundary(monkeypatch):
    agent = model(Setting(head="menu", temperature=1))
    state = deepcopy(agent.state_dict())
    teacher = TestRanker()
    teacher.queries = []
    evaluated = []
    trained = []

    def evaluate(a, projects, routing):
        assert all(t.transfer for t in projects)
        evaluated.append([p.id for p in projects])
        return {"success_probability": 0.01}

    update = Learner.update

    def check(self, ep, report):
        assert all(
            torch.equal(value, state[name])
            for name, value in self.agent.state_dict().items()
        )
        assert not self.opt.state
        assert ep.split == "train"
        before = deepcopy(ep)
        trained.append(ep.task_id)
        result = update(self, ep, report)
        assert ep == before
        return result

    monkeypatch.setattr(workflow_study, "evaluate", evaluate)
    monkeypatch.setattr(Learner, "update", check)
    rows = list(
        workflow_study.study(
            agent, teacher, ["processing", "allocation"], 42, Schedule()
        )
    )
    assert len(rows) == 10 and set(trained).isdisjoint(
        {i for group in evaluated for i in group}
    )
    for start in [0, 5]:
        group = rows[start : start + 5]
        assert [r["arm"] for r in group] == list("ABCDS")
        assert len({r["rl_loss"] for r in group}) == 1
        assert len({r["teacher_tokens"] for r in group[2:]}) == 1
        assert group[-1]["donor"] != group[-1]["source"]
    assert all(
        torch.equal(value, state[name]) for name, value in agent.state_dict().items()
    )


def test_bidirectional_and_flat_second_pass_have_matched_calls(agent):
    ep = collect(agent, Workflow(), Job("processing", 7), 7)
    for r in ep.steps:
        if len(r.menu) > 1:
            r.predictions = [{"variable": "success", "value": True, "confidence": 0.8}]
            r.assumptions = [f"{r.menu[r.action]} implies success=True"]
    ep.steps[-1].actual = "Goal work\nOutput done\nFeedback success=0\n"
    teacher = TestRanker()
    tokens = []
    for arm in "CD":
        teacher.queries = []
        report, _ = reflect(teacher, ep, arm, two_pass=True)
        assert (
            report.calls == 36 and len({r.decision_id for r in report.revisions}) == 6
        )
        assert ("04S12" in teacher.queries[18]) == (arm == "D")
        assert "04S12" not in teacher.queries[0]
        tokens.append(report.tokens)
    assert tokens[0] == tokens[1]
