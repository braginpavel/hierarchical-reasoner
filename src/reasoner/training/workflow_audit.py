"""Privileged analysis of attainable returns given a decision's information set."""

from functools import lru_cache
from itertools import product
from statistics import mean

from ..envs.workflow import generate, layout, menus, operation, phase, simulate

PRIOR = (0, 1, 2, 3, 3, 3, 3)


def completions(spec, prefix):
    """Enumerate feasible suffixes. A failed handoff is irreversible, so after
    the first five choices only one handoff suffix can dominate for each repair.
    """
    sizes = [len(m) for m in menus(spec)]
    for suffix in product(*(range(n) for n in sizes[len(prefix) : 5])):
        choices = prefix + suffix
        while len(choices) < 5 + spec.extra:
            i = len(choices) - 5
            prior = choices[3] if i == 0 else choices[-1]
            choices += (phase(spec, choices[1], i, prior),)
        if len(choices) == len(sizes):
            yield choices
        else:
            for repair in (0, 1):
                yield choices + (repair,)


def expected(spec, worlds, actions, *, costs=True):
    success = mean(float(simulate(spec, w, actions)[0]) for w in worlds)
    probability = success * (1 - spec.risk)
    if not costs:
        return probability
    # Environmental reward rescaled to (reward + 1) / 2.
    return probability - 0.02 * (actions[0] == 0) - 0.01 * actions[-1]


@lru_cache(maxsize=16384)
def optimum(spec, worlds, prefix, *, costs=True):
    return max(
        (expected(spec, worlds, c, costs=costs), c) for c in completions(spec, prefix)
    )


def values(spec, mode, prefix, *, costs=True):
    """Profile reveals the world before commitment. A skipped probe requires
    one common continuation over all compatible worlds until settlement.
    """
    if not prefix:
        return (
            mean(optimum(spec, (m,), (0,), costs=costs)[0] for m in PRIOR),
            optimum(spec, PRIOR, (1,), costs=costs)[0],
        )
    worlds = (mode,) if prefix[0] == 0 else PRIOR
    return tuple(
        optimum(spec, worlds, prefix + (j,), costs=costs)[0]
        for j in range(len(menus(spec)[len(prefix)]))
    )


def attribution(task, episode):
    spec, mode, _ = generate(task)
    root = None
    prefix = ()
    truth = {}
    for row in episode.steps:
        if len(row.menu) == 1:
            continue
        j = len(prefix)
        q = values(spec, mode, prefix)
        success = values(spec, mode, prefix, costs=False)
        best = max(q)
        kind = ("information", "strategy")[j] if j < 2 else "execution"
        fixes = [
            cmd
            for cmd, val in zip(row.menu, q, strict=True)
            if val > q[row.action] + 1e-8
        ]
        if fixes and j == 1:
            root = row.decision_id
        # Diagnostic local violations remain visible even after an irreversible
        # mistake. They are not additional causal errors in the precision score.
        local = False
        if j == 2:
            local = row.action != layout(spec, prefix[1])
        elif j == 4:
            local = row.action != operation(spec, prefix[1], prefix[3])
        truth[row.decision_id] = {
            "type": kind,
            "values": q,
            "success_values": success,
            "success_fixes": [
                cmd
                for cmd, val in zip(row.menu, success, strict=True)
                if val > success[row.action] + 1e-8
            ],
            "regret": best - q[row.action],
            "fixes": fixes,
            "known_limits": bool(prefix and prefix[0] == 0),
            "could_profile": j == 0,
            "missed_profile": bool(prefix and prefix[0] == 1),
            "blocked_by_strategy": j > 1 and root is not None and max(success) == 0,
            "local_error": local,
        }
        prefix += (row.action,)
    return truth


def grade(truth, revisions):
    proposed = {r.decision_id: r for r in revisions if not r.abstain}
    bad = {i for i, t in truth.items() if t["fixes"]}
    good = {
        i for i, r in proposed.items() if r.proposed_alternative in truth[i]["fixes"]
    }
    classes = {}
    for kind in ("strategy", "execution", "information"):
        actual = {i for i in bad if truth[i]["type"] == kind}
        guess = {i for i, r in proposed.items() if r.failure_type == kind}
        classes[kind] = [len(guess & actual), len(guess), len(actual)]
    return {
        "by_type": classes,
        "changes": len(proposed),
        "improved": len(good),
        "success_improved": sum(
            r.proposed_alternative in truth[i]["success_fixes"]
            for i, r in proposed.items()
        ),
        "false": len(proposed.keys() - bad),
        "correct": len(truth) - len(bad),
        "redundant": sum(truth[i]["blocked_by_strategy"] for i in proposed),
        "squared_error": sum(
            (r.confidence - int(i in good)) ** 2 for i, r in proposed.items()
        ),
    }
