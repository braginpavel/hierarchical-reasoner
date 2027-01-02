"""Privileged analysis. No imports from this file in training, collection or teachers."""

import random
from ast import literal_eval
from statistics import mean

from ..envs.projects import FAMILIES, PROBE, Project, Projects, choose, generate
from ..envs.protocol import Action


def mistakes(task, episode):
    """Repair one failed constraint at a time, keeping other assignments fixed.

    Score improvements here are in number of satisfied constraints. Requiring
    binary success would miss two independent bugs that mask one another.
    """
    work = generate(task)
    impossible = not any(work.fits(i) for i in range(2))
    labels = {}
    checks = iter(work.checks)
    for row in episode.steps:
        if len(row.menu) == 1 or row.menu[row.action] == PROBE:
            continue
        # Before the profile, both tight budgets are compatible. The spare
        # interaction makes profiling preferable even for a lucky guess.
        if PROBE in row.menu:
            labels[row.decision_id] = ("information", (PROBE,))
        elif impossible:
            continue
        elif row.menu[:2] == choose(work.strategies):
            if not work.fits(row.action):
                labels[row.decision_id] = ("strategy", (row.menu[1 - row.action],))
        else:
            check = next(checks)
            if not check.valid[row.action]:
                fixes = tuple(
                    cmd
                    for cmd, valid in zip(row.menu, check.valid, strict=True)
                    if valid
                )
                labels[row.decision_id] = ("execution", fixes)
    return labels


def audit(task, episode, report):
    truth = mistakes(task, episode)
    guesses = {r.decision_id: r for r in report.revisions if not r.abstain}
    hit = guesses.keys() & truth.keys()
    decisions = sum(len(s.menu) > 1 for s in episode.steps)
    tactical = [i for i in hit if truth[i][0] in ("strategy", "execution")]
    good = {i for i in hit if guesses[i].proposed_alternative in truth[i][1]}

    def ratio(a, b):
        return a / b if b else None

    return {
        "mistakes": len(truth),
        "proposals": len(guesses),
        "hits": len(hit),
        "precision": ratio(len(hit), len(guesses)),
        "recall": ratio(len(hit), len(truth)),
        "type_accuracy": ratio(
            sum(guesses[i].failure_type == truth[i][0] for i in tactical), len(tactical)
        ),
        "alternative_accuracy": ratio(len(good), len(guesses)),
        "false_revision_rate": ratio(len(guesses) - len(hit), decisions - len(truth)),
        "brier": ratio(
            sum((r.confidence - int(i in good)) ** 2 for i, r in guesses.items()),
            len(guesses),
        ),
        "impossible": task.impossible,
        "impossible_diagnosed": any(
            r.failure_type == "impossible" for r in report.revisions
        ),
        "by_type": {
            kind: sum(label[0] == kind for label in truth.values())
            for kind in ("strategy", "execution", "information")
        },
    }


def scripted(obs, menu):
    """Public-only baseline. Understands resource costs and single-source semantics."""
    if PROBE in menu:
        return PROBE
    text = obs.output
    if text.startswith("(space,time)"):
        limits = literal_eval(text.split("limits=")[1])
        for cmd in menu:
            cost = literal_eval(text.split(cmd.split()[1] + "=")[1].split(")")[0] + ")")
            if all(x <= y for x, y in zip(cost, limits)):
                return cmd
        return menu[0]

    def field(name):
        return int(text.split(name + "=")[1].split()[0])

    if "bus=" in text:
        return "CHOOSE chunk_" + str(field("bus") // field("lanes"))
    elif "target_rows=" in text:
        source = literal_eval(text.split("files=")[1].split("]")[0] + "]")
        second = source[0] != field("target_rows")
    elif "return " in text:
        second = "maximum" in text
    elif "expected_matches=" in text:
        second = field("expected_matches") == int(
            text.split("groups=")[1].split("x")[0]
        )
    elif "due=" in text:
        second = field("A") + field("B") <= field("due")
    else:
        return menu[field("failures")]
    return menu[int(second)]


def baseline(task, policy):
    rng = random.Random(task.seed + 1000000)
    env = Projects()
    obs = env.reset(task.seed, task)
    for _ in range(task.budget):
        menu = env.commands()
        if len(menu) == 1:
            cmd = menu[0]
        elif policy == "random":
            cmd = rng.choice(menu)
        elif policy == "scripted":
            cmd = scripted(obs, menu)
        elif policy == "oracle":
            if env.plan is None:
                cmd = menu[int(env.work.fits(1))]
            else:
                cmd = menu[env.work.checks[len(env.implementation)].valid.index(True)]
        else:
            raise ValueError(policy)
        obs, _, done, info = env.step(Action.parse(cmd))
        if done:
            return info["score"]
    raise AssertionError("budget overrun")


def benchmark(n=100):
    return {
        family: {
            policy: mean(baseline(Project(family, i, True), policy) for i in range(n))
            for policy in ("random", "scripted", "oracle")
        }
        for family in FAMILIES
    }
