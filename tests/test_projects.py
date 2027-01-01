from types import SimpleNamespace

import pytest

from reasoner.envs.projects import FAMILIES, PROBE, Project, Projects, generate
from reasoner.envs.protocol import Action
from reasoner.training.project_evaluation import audit, benchmark, mistakes
from reasoner.training.retrospective import Report, Revision, condition


def scripted_episode(task, *, probe=True, bad_plan=False, bug=False):
    """Evaluator fixture with controlled interventions. Never used by a learner."""
    env = Projects()
    obs = env.reset(task.seed, task)
    rows = []
    while True:
        menu = env.commands()
        if len(menu) == 1:
            index = 0
        elif probe and PROBE in menu:
            index = menu.index(PROBE)
        elif env.plan is None:
            index = int(env.work.fits(1)) ^ bad_plan
        else:
            pos = len(env.implementation)
            index = env.work.checks[pos].valid.index(not (bug and pos == 0))
        rows.append(
            SimpleNamespace(
                decision_id=len(rows), menu=menu, action=index, observed=obs.text()
            )
        )
        obs, reward, done, info = env.step(Action.parse(menu[index]))
        if done:
            return SimpleNamespace(steps=rows), info["score"]
        assert reward == 0 and info["score"] == 0 and len(rows) < task.budget


@pytest.mark.parametrize("family", FAMILIES)
def test_attribution(family):
    task = Project(family, 0)
    for probe, bad, bug, kinds in [
        (True, False, False, []),
        (True, True, False, ["strategy"]),
        (False, True, False, ["information"]),
        (True, False, True, ["execution"]),
        (True, True, True, ["strategy", "execution"]),
    ]:
        ep, score = scripted_episode(task, probe=probe, bad_plan=bad, bug=bug)
        assert bool(score) == (not kinds)
        truth = mistakes(task, ep)
        assert [x[0] for x in truth.values()] == kinds
        if not probe:
            assert truth[1][1] == (PROBE,)
        if kinds:
            report = Report(
                [
                    Revision(
                        i,
                        k,
                        [len(ep.steps) - 1],
                        cmd[0],
                        condition(ep.steps[i]),
                        0.8,
                        False,
                    )
                    for i, (k, cmd) in truth.items()
                ]
            )
            stats = audit(task, ep, report)
            assert (
                stats["precision"]
                == stats["recall"]
                == stats["alternative_accuracy"]
                == 1
            )
            assert stats["false_revision_rate"] == 0
            assert stats["brier"] == pytest.approx(0.04)
            if probe:
                assert stats["type_accuracy"] == 1
    impossible = Project(family, 0, impossible=True)
    ep, score = scripted_episode(impossible)
    assert score == 0 and mistakes(impossible, ep) == {}


@pytest.mark.parametrize("family", FAMILIES)
def test_structure_limits_and_public_surface(family):
    assert generate(Project(family, 3)) == generate(Project(family, 3))
    assert (
        generate(Project(family, 3)).description
        != generate(Project(family, 3, True)).description
    )
    assert {generate(Project(family, s)).fits(0) for s in range(32)} == {False, True}
    for size in (9, 16, 32):
        task = Project(family, 2, True, size)
        for probe in (False, True):
            ep, score = scripted_episode(task, probe=probe)
            assert len(ep.steps) == size - 1 + probe and score == 1
    first, second = Projects(), Projects()
    assert first.reset(1, Project(family, 1)) == second.reset(
        1, Project(family, 1, impossible=True)
    )
    begin = Action.parse(first.commands()[0])
    assert first.step(begin) == second.step(begin)
    assert first.commands() == second.commands()
    with pytest.raises(ValueError):
        first.step(Action.parse("CALL shell"))
    assert first.step(Action.parse(PROBE)) != second.step(Action.parse(PROBE))
    with pytest.raises(ValueError):
        first.step(Action.parse(PROBE))


def test_baselines():
    for result in benchmark().values():
        assert result["random"] + 0.1 < result["scripted"] < result["oracle"] == 1
    with pytest.raises(ValueError):
        Project("processing", 0, budget=33)


def test_wrong_repair_of_real_mistake():
    task = Project("processing", 7)
    episode, _ = scripted_episode(task, bug=True)
    ((i, (_, fixes)),) = mistakes(task, episode).items()
    row = episode.steps[i]
    wrong = next(
        cmd for cmd in row.menu if cmd != row.menu[row.action] and cmd not in fixes
    )
    stats = audit(
        task,
        episode,
        Report([Revision(i, "strategy", [i], wrong, condition(row), 1.0, False)]),
    )
    assert stats["precision"] == 1 and stats["alternative_accuracy"] == 0
    assert stats["type_accuracy"] == 0 and stats["brier"] == 1
